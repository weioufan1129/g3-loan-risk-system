import os
import re
import json
import uuid
import io
from collections import Counter
from datetime import datetime
import streamlit as st
import boto3
from botocore.exceptions import ClientError
import numpy as np
import pandas as pd
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

# =====================================================================
# 頁面與全專案統一門檻設定 (謹慎版風控基準)
# =====================================================================
st.set_page_config(
    page_title="G3 | 智慧財力核實與授信風險初審系統",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

CONFIDENCE_THRESHOLD = 0.85   # 全專案統一信心度直通門檻 (85%)
SHARPNESS_THRESHOLD = 35.0    # 影像清晰度最低門檻
MIN_RESOLUTION = (400, 250)   # 最低解析度門檻
DBR_MULTIPLIER = 22           # 金管會無擔保債務 DBR 22 倍上限
TARGET_PROD_REGION = "ap-east-2"

# =====================================================================
# 1. 快取載入輕量 OCR 引擎
# =====================================================================
@st.cache_resource
def get_ocr_engine():
    return RapidOCR()

# =====================================================================
# 2. AWS S3 連線初始化 (讀取 Streamlit Secrets 或環境變數)
# =====================================================================
def get_s3_client_and_bucket():
    try:
        aws_key = st.secrets.get("AWS_ACCESS_KEY_ID", os.getenv("AWS_ACCESS_KEY_ID", ""))
        aws_secret = st.secrets.get("AWS_SECRET_ACCESS_KEY", os.getenv("AWS_SECRET_ACCESS_KEY", ""))
        aws_token = st.secrets.get("AWS_SESSION_TOKEN", os.getenv("AWS_SESSION_TOKEN", ""))
        aws_region = st.secrets.get("AWS_REGION", os.getenv("AWS_REGION", "us-east-1"))
        bucket_name = st.secrets.get("S3_BUCKET_NAME", os.getenv("S3_BUCKET_NAME", ""))
    except Exception:
        aws_key = os.getenv("AWS_ACCESS_KEY_ID", "")
        aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY", "")
        aws_token = os.getenv("AWS_SESSION_TOKEN", "")
        aws_region = os.getenv("AWS_REGION", "us-east-1")
        bucket_name = os.getenv("S3_BUCKET_NAME", "")

    if not aws_key or not aws_secret or not bucket_name:
        return None, None, aws_region, "尚未設定完整的 AWS 憑證或 S3_BUCKET_NAME。"

    try:
        session_kwargs = {
            "aws_access_key_id": aws_key,
            "aws_secret_access_key": aws_secret,
            "region_name": aws_region,
        }
        if aws_token:
            session_kwargs["aws_session_token"] = aws_token

        s3 = boto3.client("s3", **session_kwargs)
        s3.head_bucket(Bucket=bucket_name)
        return s3, bucket_name, aws_region, None
    except ClientError as e:
        err_code = e.response.get("Error", {}).get("Code", "Unknown")
        return None, bucket_name, aws_region, f"S3 連線錯誤 ({err_code})：{e.response['Error'].get('Message', '')}"
    except Exception as e:
        return None, bucket_name, aws_region, f"連線異常：{str(e)}"

# =====================================================================
# 3. 影像品質前置檢測 (攔截模糊與低解析度附件)
# =====================================================================
def check_image_quality(pil_img):
    w, h = pil_img.size
    if w < MIN_RESOLUTION[0] or h < MIN_RESOLUTION[1]:
        return False, 0.0, f"解析度過低 ({w}x{h} < {MIN_RESOLUTION[0]}x{MIN_RESOLUTION[1]})"

    gray = pil_img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)
    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)
    sharpness = float(np.var(gx) + np.var(gy))

    if sharpness < SHARPNESS_THRESHOLD:
        return False, round(sharpness, 2), f"影像過於模糊 (清晰度 {sharpness:.1f} < {SHARPNESS_THRESHOLD})"

    return True, round(sharpness, 2), "畫質通過"

# =====================================================================
# 4. OCR 文字正規化與身分證容錯抽取
# =====================================================================
def normalize_ocr_text(text):
    """消除空格、全形空格與連字號並轉大寫，避免 OCR 切字導致比對失敗"""
    if not text:
        return ""
    return text.replace(" ", "").replace(" ", "").replace("-", "").strip().upper()

def extract_tw_id(clean_text):
    """容錯抽取台灣 10 碼身分證字號（修正首碼英文字母被 OCR 誤判為數字的情況）"""
    # 1. 標準 10 碼台灣身分證格式
    m = re.search(r"[A-Z][1289]\d{8}", clean_text)
    if m:
        return m.group(0)

    # 2. 常見首碼 OCR 誤判修復 (如 0->O, 1->I, 8->B, 5->S)
    m_fuzzy = re.search(r"[0185][12]\d{8}", clean_text)
    if m_fuzzy:
        raw = m_fuzzy.group(0)
        fix_map = {"0": "O", "1": "I", "8": "B", "5": "S"}
        return fix_map.get(raw[0], raw[0]) + raw[1:]

    return None

# =====================================================================
# 5. 真實 OCR 文字辨識 + 謹慎版信心度 + 跨欄位交叉稽核
# =====================================================================
def analyze_single_document(pil_img, fname, sharpness, applicant_name, applicant_id, declared_salary):
    ocr = get_ocr_engine()
    img_np = np.array(pil_img.convert("RGB"))
    ocr_result, _ = ocr(img_np)

    if not ocr_result:
        return {
            "filename": fname,
            "doc_type": "無法辨識文件",
            "extracted_salary": 0,
            "confidence": 0.0,
            "sharpness": sharpness,
            "has_debt": False,
            "debt_detail": "無",
            "is_part_time": False,
            "doc_id_found": None,
            "doc_name_found": False,
            "doc_id_matched": False,
            "penalties": ["OCR 未能抽取任何有效文字"]
        }

    all_texts = []
    key_confs = []
    penalties = []

    clean_input_name = normalize_ocr_text(applicant_name)
    clean_input_id = normalize_ocr_text(applicant_id)

    for box, text, conf in ocr_result:
        conf = float(conf)
        all_texts.append(text)
        # 僅採計核心關鍵欄位的 OCR 信心分數，避免被版頭/免責聲明雜訊拉高平均
        if any(k in text for k in ["姓名", "戶名", "身分證", "薪", "入帳", "給付", "投保", "金額", "餘額"]) or (
            clean_input_name and clean_input_name[:1] in text
        ):
            key_confs.append(conf)

    full_text = " ".join(all_texts)
    clean_text = normalize_ocr_text(full_text)

    # --- A. 自動辨識文件類型 ---
    doc_types = []
    if any(k in clean_text for k in ["薪資轉帳", "活期儲蓄", "存入金額", "帳戶餘額", "存摺"]):
        doc_types.append("薪轉存摺入帳明細")
    if any(k in clean_text for k in ["扣繳暨免扣繳憑單", "扣繳憑單", "給付總額", "薪資所得"]):
        doc_types.append("年度各類所得扣繳憑單")
    if any(k in clean_text for k in ["勞工保險", "被保險人", "投保資料表", "投保薪資"]):
        doc_types.append("勞保投保薪資明細")

    doc_type_str = " + ".join(doc_types) if doc_types else "一般財力證明文件"

    # --- B. 抽取文件內真實身分證字號與姓名比對 (嚴格核對) ---
    doc_id_found = extract_tw_id(clean_text)
    doc_name_found = bool(clean_input_name and clean_input_name in clean_text)
    doc_id_matched = bool(doc_id_found and len(clean_input_id) == 10 and doc_id_found == clean_input_id)

    # --- C. 抽取真實月薪金額 ---
    salary_candidates = []
    for line in all_texts:
        nums = [int(n.replace(",", "")) for n in re.findall(r"\b\d{2,3},\d{3}\b", line)]
        for n in nums:
            if 15000 <= n <= 500000:
                if any(k in line for k in ["給付總額", "年薪"]):
                    salary_candidates.append(int(round(n / 13)))
                elif not any(k in line for k in ["餘額", "扣繳稅額", "支出", "融資", "自動扣"]):
                    salary_candidates.append(n)

    if salary_candidates:
        extracted_salary = Counter(salary_candidates).most_common(1)[0][0]
    else:
        extracted_salary = declared_salary
        penalties.append("未明確抽取出千分位薪資欄位")

    # --- D. 偵測異常負債扣款與部分工時紅旗 ---
    debt_keywords = ["融資", "中租", "裕融", "和潤", "當鋪", "民間借貸", "催收"]
    matched_debts = [kw for kw in debt_keywords if kw in clean_text]
    has_debt = len(matched_debts) > 0
    debt_detail = f"偵測到異常扣款 ({'/'.join(matched_debts)})" if has_debt else "無"

    is_part_time = "部分工時" in clean_text

    # --- E. 謹慎版信心度計算 (木桶原理 + 缺失/不符罰則 + 清晰度扣分) ---
    if key_confs:
        base_conf = 0.65 * min(key_confs) + 0.35 * (sum(key_confs) / len(key_confs))
    else:
        base_conf = min(float(item[2]) for item in ocr_result) * 0.85
        penalties.append("未偵測到核心財力欄位字樣")

    if not doc_name_found:
        base_conf -= 0.18
        penalties.append(f"文件內未核對到申貸人姓名 ({applicant_name})")

    if not doc_id_found:
        base_conf -= 0.15
        penalties.append("未能完整辨識 10 碼身分證字號")
    elif not doc_id_matched:
        base_conf -= 0.25
        penalties.append(f"文件身分證 ({doc_id_found}) 與表單輸入 ({clean_input_id}) 不符")

    if 35.0 <= sharpness < 85.0:
        blur_penalty = round((85.0 - sharpness) / 50.0 * 0.12, 2)
        base_conf -= blur_penalty
        penalties.append(f"影像清晰度偏低 ({sharpness:.1f})，信心度下修 {int(blur_penalty*100)}%")

    final_conf = round(max(0.0, min(0.99, base_conf)), 2)

    return {
        "filename": fname,
        "doc_type": doc_type_str,
        "extracted_salary": extracted_salary,
        "confidence": final_conf,
        "sharpness": sharpness,
        "has_debt": has_debt,
        "debt_detail": debt_detail,
        "is_part_time": is_part_time,
        "doc_id_found": doc_id_found,
        "doc_name_found": doc_name_found,
        "doc_id_matched": doc_id_matched,
        "penalties": penalties
    }

# =====================================================================
# 6. 多檔歸戶與跨文件綜合風控初審引擎
# =====================================================================
def process_applicant_submission(s3, bucket, region, name, id_num, declared_sal, loan_amt, uploaded_files):
    case_id = f"LN-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:4].upper()}"
    valid_docs = []
    rejected_docs = []

    clean_input_name = name.strip()
    clean_input_id = normalize_ocr_text(id_num)

    for f in uploaded_files:
        file_bytes = f.getvalue()
        pil_img = Image.open(io.BytesIO(file_bytes))
        passed, sharpness, msg = check_image_quality(pil_img)

        if not passed:
            rejected_docs.append({"filename": f.name, "reason": msg})
            continue

        doc_analysis = analyze_single_document(
            pil_img=pil_img,
            fname=f.name,
            sharpness=sharpness,
            applicant_name=clean_input_name,
            applicant_id=clean_input_id,
            declared_salary=declared_sal
        )

        s3_raw_key = f"raw-zone/{case_id}/{f.name}"
        s3.put_object(
            Bucket=bucket,
            Key=s3_raw_key,
            Body=file_bytes,
            ContentType=f.type or "image/png"
        )
        doc_analysis["s3_raw_key"] = s3_raw_key
        valid_docs.append(doc_analysis)

    if not valid_docs:
        return None, rejected_docs

    verified_salary = min(d["extracted_salary"] for d in valid_docs)
    min_conf = min(d["confidence"] for d in valid_docs)
    avg_conf = round(sum(d["confidence"] for d in valid_docs) / len(valid_docs), 3)
    dbr_max_limit = verified_salary * DBR_MULTIPLIER

    alerts = []

    # 規則 0：檢核表單輸入的身分證格式是否合法 (1碼英文 + 9碼數字)
    if not re.match(r"^[A-Z][1289]\d{8}$", clean_input_id):
        alerts.append(f"INVALID_INPUT_ID: 表單輸入的身分證字號格式異常 ({clean_input_id})，非標準 10 碼格式")

    # 規則 1：嚴格反向核對身分證字號與姓名（只要沒核對成功就一律亮紅燈攔截）
    for d in valid_docs:
        if not d["doc_id_found"]:
            alerts.append(f"IDENTITY_UNVERIFIED: 附件《{d['filename']}》未能完整辨識 10 碼身分證字號，無法核實身分")
        elif d["doc_id_found"] != clean_input_id:
            alerts.append(f"IDENTITY_MISMATCH: 附件《{d['filename']}》身分證 ({d['doc_id_found']}) 與表單輸入 ({clean_input_id}) 不符")

        if not d["doc_name_found"]:
            alerts.append(f"NAME_MISMATCH: 附件《{d['filename']}》未核對到申貸人姓名「{clean_input_name}」，疑為他人證件或戶名不符")

    # 規則 2：自填月薪與文件核實月薪落差 (> 10%)
    if declared_sal > 0:
        diff_ratio = abs(declared_sal - verified_salary) / declared_sal
        if diff_ratio > 0.10:
            alerts.append(f"INCOME_MISMATCH: 自填月薪 ({declared_sal:,}) 與文件核實月薪 ({verified_salary:,}) 落差達 {diff_ratio*100:.1f}%")

    # 規則 3：DBR 22 倍負債比超限
    if loan_amt > dbr_max_limit:
        alerts.append(f"DBR_EXCEEDED: 申請額度 ({loan_amt:,}) 超過核實月薪 22 倍上限 ({dbr_max_limit:,})")

    # 規則 4：隱性負債融資扣款預警
    if any(d["has_debt"] for d in valid_docs):
        alerts.append("HIDDEN_DEBT_ALERT: 存摺明細偵測到融資公司固定扣款紀錄，請核算真實月付金與負債比")

    # 規則 5：勞保部分工時預警
    if any(d["is_part_time"] for d in valid_docs):
        alerts.append("PART_TIME_EMPLOYMENT: 勞保明細顯示為「部分工時」投保，請覆核收入穩定性")

    # 規則 6：謹慎版信心度門檻 (< 85%)
    if min_conf < CONFIDENCE_THRESHOLD:
        alerts.append(f"LOW_CONFIDENCE: 附件最低信心度 ({int(min_conf*100)}%) 低於謹慎直通門檻 ({int(CONFIDENCE_THRESHOLD*100)}%)")

    # 規則 7：部分附件影像瑕疵遭攔截
    if rejected_docs:
        alerts.append(f"PARTIAL_POOR_IMAGE: 共 {len(rejected_docs)} 份附件因畫質模糊或解析度不足遭前置攔截")

    # 最終路由決策
    if not alerts:
        routing_status = "STP_APPROVED"
        risk_level = "LOW"
    else:
        routing_status = "NEED_MANUAL_REVIEW"
        high_risk_tags = ("IDENTITY", "NAME_MISMATCH", "INVALID_INPUT_ID", "DBR", "DEBT")
        risk_level = "HIGH" if len(alerts) >= 2 or any(tag in a for a in alerts for tag in high_risk_tags) else "MEDIUM"

    case_record = {
        "case_id": case_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "applicant_name": clean_input_name,
        "applicant_id": clean_input_id,
        "declared_salary": declared_sal,
        "verified_salary": verified_salary,
        "loan_amount": loan_amt,
        "dbr_max_limit": dbr_max_limit,
        "valid_doc_count": len(valid_docs),
        "rejected_doc_count": len(rejected_docs),
        "min_confidence": min_conf,
        "avg_confidence": avg_conf,
        "routing_status": routing_status,
        "risk_level": risk_level,
        "alerts": alerts,
        "documents": valid_docs,
        "rejected_documents": rejected_docs,
        "reviewer_decision": "PENDING_AUTO_STP" if routing_status == "STP_APPROVED" else "PENDING_HITL",
        "reviewer_note": "系統自動初審完成，待專員確認"
    }

    s3_json_key = f"processed-zone/{case_id}.json"
    s3.put_object(
        Bucket=bucket,
        Key=s3_json_key,
        Body=json.dumps(case_record, ensure_ascii=False, indent=2).encode("utf-8"),
        ContentType="application/json"
    )

    return case_record, rejected_docs

# =====================================================================
# 7. 從 S3 讀取所有已處理案件 (相容舊版 JSON 欄位避免 KeyError)
# =====================================================================
def load_all_cases_from_s3(s3, bucket):
    cases = []
    try:
        resp = s3.list_objects_v2(Bucket=bucket, Prefix="processed-zone/")
        for obj in resp.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
                data = json.loads(body)
                if not isinstance(data, dict):
                    continue
                data.setdefault("case_id", key.split("/")[-1].replace(".json", ""))
                data.setdefault("applicant_name", data.get("name", "舊版測試案件"))
                data.setdefault("applicant_id", data.get("id_number", "N/A"))
                data.setdefault("declared_salary", data.get("input_salary", 0))
                data.setdefault("verified_salary", data.get("extracted_salary", 0))
                data.setdefault("loan_amount", data.get("loan_amt", 0))
                data.setdefault("dbr_max_limit", data["verified_salary"] * DBR_MULTIPLIER)
                data.setdefault("valid_doc_count", len(data.get("documents", [])))
                data.setdefault("min_confidence", data.get("confidence", 0.90))
                data.setdefault("avg_confidence", data.get("confidence", 0.90))
                data.setdefault("routing_status", data.get("status", "NEED_MANUAL_REVIEW"))
                data.setdefault("risk_level", "MEDIUM")
                data.setdefault("alerts", [])
                data.setdefault("documents", [])
                cases.append(data)
        cases.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    except Exception as e:
        st.error(f"讀取 S3 案件列表失敗：{e}")
    return cases

# =====================================================================
# 8. 主介面與側邊欄渲染
# =====================================================================
s3_client, s3_bucket, current_region, conn_err = get_s3_client_and_bucket()

with st.sidebar:
    with st.expander("☁️ AWS S3 雲端連線設定", expanded=bool(conn_err)):
        if conn_err:
            st.error(conn_err)
        else:
            st.success(f"已連線至 `{s3_bucket}` (`{current_region}`)")

    st.markdown("### 👤 申貸人線上進件模擬")
    st.caption("一位申貸人可一次上傳多份財力證明，系統將自動執行 OCR 文字抽取、身分證與姓名比對及跨文件風控初審：")

    in_name = st.text_input("1. 申貸人姓名", value="王志明")
    in_id = st.text_input("2. 身分證字號 (10碼完整比對)", value="A123456789")
    in_sal = st.number_input("3. 線上表單自填月薪 (TWD)", min_value=10000, max_value=1000000, value=65000, step=1000)
    in_loan = st.number_input("4. 申請信用貸款額度 (TWD)", min_value=50000, max_value=10000000, value=1200000, step=50000)
    in_files = st.file_uploader(
        "5. 一次選取該申貸人的多份財力證明",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    submit_btn = st.button("🚀 送出本案所有附件至 S3 綜合初審", type="primary", use_container_width=True)

    if submit_btn:
        if not s3_client:
            st.error("請先確認 AWS S3 連線憑證有效。")
        elif not in_files:
            st.warning("請至少選取 1 份財力證明圖片檔案。")
        else:
            with st.spinner("正在執行影像品質檢測、OCR 文字解析與 S3 歸戶初審..."):
                case_res, rej_list = process_applicant_submission(
                    s3_client, s3_bucket, current_region,
                    in_name, in_id, in_sal, in_loan, in_files
                )
                if not case_res:
                    st.error(f"🚫 全案退回補件 (POOR_IMAGE_QUALITY)：所有上傳圖片皆未通過畫質檢測（{rej_list[0]['reason']}），未寫入 S3。")
                else:
                    st.success(f"✅ 案件 `{case_res['case_id']}` 已寫入 S3！判定結果：`{case_res['routing_status']}`")
                    st.rerun()

# 主畫面標題與頂部 KPI
st.title("🏦 G3 | 智慧財力核實與授信風險初審系統")
st.caption(f"多檔歸戶綜合風控工作台 (OCR + HITL) ｜ 實機儲存：`AWS S3 ({current_region})` ｜ 謹慎信心度門檻：`{int(CONFIDENCE_THRESHOLD*100)}%`")

if not s3_client:
    st.warning("⚠️ 目前尚未成功連線至 AWS S3，請檢查 Streamlit Secrets 中的金鑰與儲存貯體設定。")
    st.stop()

all_cases = load_all_cases_from_s3(s3_client, s3_bucket)

total_cases = len(all_cases)
total_docs = sum(c.get("valid_doc_count", 0) for c in all_cases)
stp_cases = sum(1 for c in all_cases if c.get("routing_status") == "STP_APPROVED")
hitl_cases = sum(1 for c in all_cases if c.get("routing_status") == "NEED_MANUAL_REVIEW")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("S3 累計申貸案件數", f"{total_cases} 案")
k2.metric("累計有效財力附件數", f"{total_docs} 份")
k3.metric("直接通關 (STP)", f"{stp_cases} 案", f"低風險且全附件 ≥{int(CONFIDENCE_THRESHOLD*100)}%")
k4.metric("待人工覆核 (HITL)", f"{hitl_cases} 案", "需專員確認預警", delta_color="inverse")
k5.metric("實機測試區域", current_region, f"目標生產環境: {TARGET_PROD_REGION}")

st.divider()

if not all_cases:
    st.info("📭 目前 S3 (`processed-zone/`) 尚無申貸案件。請從左側邊欄模擬一位申貸人，並一次選取多份財力證明圖片上傳！")
    st.stop()

# 專員雙欄式風控工作台
col_sel, col_ref = st.columns([4, 1])
case_options = {
    f"[{c['routing_status']}] {c['case_id']} — {c['applicant_name']} ({c['applicant_id']})｜共 {c['valid_doc_count']} 份有效附件｜風險: {c['risk_level']}": c
    for c in all_cases
}
selected_label = col_sel.selectbox("選擇要審核的申貸案件：", list(case_options.keys()), label_visibility="collapsed")
if col_ref.button("🔄 重新同步 S3", use_container_width=True):
    st.rerun()

curr_case = case_options[selected_label]
left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader(f"📁 申貸人上傳財力附件組 (共 {curr_case['valid_doc_count']} 份通過品質檢測)")
    docs = curr_case.get("documents", [])
    if docs:
        doc_labels = [f"附件 {idx+1}: {d['doc_type']} ({d['filename']})" for idx, d in enumerate(docs)]
        chosen_doc_idx = st.radio("切換檢視附件：", range(len(docs)), format_func=lambda i: doc_labels[i], horizontal=True)
        chosen_doc = docs[chosen_doc_idx]

        try:
            img_obj = s3_client.get_object(Bucket=s3_bucket, Key=chosen_doc["s3_raw_key"])
            st.image(img_obj["Body"].read(), use_container_width=True)
        except Exception as e:
            st.error(f"無法載入 S3 原圖：{e}")

        if chosen_doc.get("penalties"):
            st.warning("🔍 **本附件謹慎信心度扣分明細**：\n" + "\n".join([f"- {p}" for p in chosen_doc["penalties"]]))

with right_col:
    st.subheader("🔍 跨文件綜合財力核實與風險初審")

    if curr_case["routing_status"] == "STP_APPROVED":
        st.success(f"✅ **系統判定：直接通關 (`STP_APPROVED`) ｜ 風險等級：低風險 (`{curr_case['risk_level']}`)**")
    else:
        st.error(f"🚨 **系統判定：轉人工覆核佇列 (`NEED_MANUAL_REVIEW`) ｜ 風險等級：`{curr_case['risk_level']}`**")

    if curr_case.get("alerts"):
        st.markdown("#### ⚠️ 觸發風控預警明細 (紅框高亮標記)")
        for alert in curr_case["alerts"]:
            st.error(f"🔴 {alert}")

    st.markdown("#### 📊 綜合財務核實指標 (彙整自 S3 多檔 JSON)")
    m1, m2 = st.columns(2)
    m1.markdown(f"**申貸人資訊：** `{curr_case['applicant_name']} ({curr_case['applicant_id']})`")
    m1.markdown(f"**線上自填月薪：** `${curr_case['declared_salary']:,}`")
    m1.markdown(f"**綜合核實月薪：** `${curr_case['verified_salary']:,}`")

    m2.markdown(f"**申請貸款額度：** `${curr_case['loan_amount']:,}`")
    m2.markdown(f"**DBR 22倍上限：** `${curr_case['dbr_max_limit']:,}`")
    m2.markdown(f"**最低/平均信心度：** `{int(curr_case['min_confidence']*100)}% / {curr_case['avg_confidence']*100:.1f}%`")

    st.markdown("#### 📑 各附件逐檔解析摘要")
    summary_rows = []
    for d in docs:
        summary_rows.append({
            "檔名": d["filename"],
            "文件類型": d["doc_type"],
            "識別身分證": d.get("doc_id_found") or "未辨識",
            "姓名核對": "✅ 相符" if d.get("doc_name_found") else "❌ 不符",
            "單檔識別月薪": f"${d['extracted_salary']:,}",
            "謹慎信心度": f"{int(d['confidence']*100)}%",
            "異常扣款": d.get("debt_detail", "無")
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("#### ✍️ 專員最終決策操作 (同步寫回 S3)")
    final_sal = st.number_input("確認最終採計月薪 (TWD)", value=int(curr_case["verified_salary"]), step=1000, key=f"sal_{curr_case['case_id']}")
    note_txt = st.text_input("覆核備註 (留存稽核軌跡)", value=curr_case.get("reviewer_note", ""), key=f"note_{curr_case['case_id']}")

    b1, b2 = st.columns(2)
    if b1.button("✅ 確認無誤，核准建檔並寫入 S3", use_container_width=True, key=f"ok_{curr_case['case_id']}"):
        curr_case["verified_salary"] = final_sal
        curr_case["reviewer_decision"] = "MANUAL_APPROVED"
        curr_case["reviewer_note"] = note_txt
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=f"processed-zone/{curr_case['case_id']}.json",
            Body=json.dumps(curr_case, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json"
        )
        st.success("已更新專員最終核准決策並寫入 S3！")
        st.rerun()

    if b2.button("↩️ 全案退回補件並移除", use_container_width=True, key=f"del_{curr_case['case_id']}"):
        for d in docs:
            try:
                s3_client.delete_object(Bucket=s3_bucket, Key=d["s3_raw_key"])
            except Exception:
                pass
        s3_client.delete_object(Bucket=s3_bucket, Key=f"processed-zone/{curr_case['case_id']}.json")
        st.warning("已退回補件並從 S3 移除本案所有檔案！")
        st.rerun()