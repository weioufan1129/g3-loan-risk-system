import os
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUTPUT_DIR = "synthetic_financial_docs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_chinese_font(size):
    """尋找系統內的繁體中文字型"""
    font_paths = [
        "C:/Windows/Fonts/msjh.ttc",              # Windows 微軟正黑體
        "C:/Windows/Fonts/kaiu.ttf",              # Windows 標楷體
        "/System/Library/Fonts/PingFang.ttc",     # macOS 蘋方體
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_TITLE = get_chinese_font(24)
FONT_SUB = get_chinese_font(16)
FONT_TEXT = get_chinese_font(14)
FONT_SMALL = get_chinese_font(12)

# =====================================================================
# 繪製各類財力證明圖檔 (完整姓名、完整身分證字號、完整銀行帳號)
# =====================================================================

def draw_passbook(filename, applicant_name, id_num, account_num, bank_name, company_name, salary, has_debt, is_blur):
    """繪製薪轉存摺明細"""
    img = Image.new("RGB", (820, 480), color=(250, 252, 255))
    draw = ImageDraw.Draw(img)

    # 標題列
    header_color = (20, 83, 45) if "國泰" in bank_name else (25, 65, 120)
    draw.rectangle([20, 15, 800, 75], fill=header_color)
    draw.text((35, 30), f"{bank_name} 薪資轉帳活期儲蓄存款明細", fill=(255, 255, 255), font=FONT_TITLE)

    # 完整基本資料 (無遮罩)
    draw.text((35, 95), f"戶名：{applicant_name}    身分證字號：{id_num}", fill=(30, 30, 30), font=FONT_SUB)
    draw.text((35, 122), f"帳號：{account_num}    發薪單位：{company_name}", fill=(60, 60, 60), font=FONT_TEXT)

    # 表格欄位
    draw.rectangle([30, 158, 790, 193], fill=(235, 242, 248))
    draw.text((45, 166), "交易日期", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((185, 166), "交易摘要", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((375, 166), "支出金額 (TWD)", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((525, 166), "存入金額 (TWD)", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((670, 166), "帳戶餘額", fill=(20, 20, 20), font=FONT_TEXT)

    balance = 112000
    months = ["2026/09", "2026/10", "2026/11"]
    rows = []

    for m in months:
        balance += salary
        rows.append((f"{m}/05", "薪資轉帳入帳", "-", f"{salary:,}", f"{balance:,}", (0, 110, 40)))
        if has_debt:
            debt_pay = 18500
            balance -= debt_pay
            rows.append((f"{m}/15", "中租融資自動扣款", f"{debt_pay:,}", "-", f"{balance:,}", (185, 28, 28)))
        else:
            exp = random.randint(10000, 15000)
            balance -= exp
            rows.append((f"{m}/18", "信用卡自動扣繳", f"{exp:,}", "-", f"{balance:,}", (60, 60, 60)))

    y = 208
    for dt, desc, out_amt, in_amt, bal, color in rows[:5]:
        draw.text((45, y), dt, fill=(40, 40, 40), font=FONT_TEXT)
        draw.text((185, y), desc, fill=color, font=FONT_TEXT)
        draw.text((390, y), out_amt, fill=color, font=FONT_TEXT)
        draw.text((535, y), in_amt, fill=color, font=FONT_TEXT)
        draw.text((670, y), bal, fill=(40, 40, 40), font=FONT_TEXT)
        draw.line([30, y + 26, 790, y + 26], fill=(225, 225, 225), width=1)
        y += 35

    draw.text((35, 445), "僅供 G3《智慧財力核實與授信風險初審系統》期末專題測試使用 (合成測試樣本)", fill=(140, 140, 140), font=FONT_SMALL)

    if is_blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    img.save(os.path.join(OUTPUT_DIR, filename), "PNG")


def draw_tax(filename, applicant_name, id_num, company_name, tax_id, salary, is_blur):
    """繪製年度扣繳憑單"""
    img = Image.new("RGB", (820, 480), color=(255, 254, 248))
    draw = ImageDraw.Draw(img)

    annual_income = salary * 13
    tax = int(annual_income * 0.05)
    net_pay = annual_income - tax

    draw.rectangle([20, 15, 800, 460], outline=(90, 70, 40), width=2)
    draw.text((190, 35), "114年度 各類所得扣繳暨免扣繳憑單 (合成測試)", fill=(40, 30, 10), font=FONT_TITLE)
    draw.line([20, 80, 800, 80], fill=(90, 70, 40), width=2)

    draw.text((40, 105), f"所得人姓名：{applicant_name}", fill=(20, 20, 20), font=FONT_SUB)
    draw.text((420, 105), f"國民身分證統一編號：{id_num}", fill=(20, 20, 20), font=FONT_SUB)
    draw.text((40, 145), "所得類別：薪資所得 (50)", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((420, 145), "所得所屬期間：114年01月至114年12月", fill=(20, 20, 20), font=FONT_TEXT)

    draw.rectangle([40, 190, 780, 285], outline=(120, 110, 90), width=1, fill=(250, 248, 235))
    draw.text((60, 208), f"給付總額 (年收入)：新台幣 {annual_income:,} 元", fill=(0, 90, 40), font=FONT_SUB)
    draw.text((60, 248), f"扣繳稅額：新台幣 {tax:,} 元    給付淨額：新台幣 {net_pay:,} 元", fill=(40, 40, 40), font=FONT_TEXT)

    draw.text((40, 315), f"扣繳單位名稱：{company_name}", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((40, 350), f"扣繳單位統一編號：{tax_id}    地址：台中市西屯區文華路100號", fill=(60, 60, 60), font=FONT_TEXT)
    draw.text((40, 430), "僅供 G3《智慧財力核實與授信風險初審系統》期末專題測試使用 (合成測試樣本)", fill=(140, 140, 140), font=FONT_SMALL)

    if is_blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    img.save(os.path.join(OUTPUT_DIR, filename), "PNG")


def draw_labor(filename, applicant_name, id_num, company_name, salary, is_blur):
    """繪製勞保投保明細"""
    img = Image.new("RGB", (820, 480), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)

    draw.rectangle([20, 15, 800, 75], fill=(30, 80, 130))
    draw.text((35, 30), "勞工保險被保險人投保資料表 (明細)", fill=(255, 255, 255), font=FONT_TITLE)

    draw.text((35, 95), f"被保險人姓名：{applicant_name}    身分證統一編號：{id_num}", fill=(30, 30, 30), font=FONT_SUB)
    draw.text((35, 122), "列印日期：115年12月01日    查詢單位：勞動部勞工保險局", fill=(60, 60, 60), font=FONT_TEXT)

    draw.rectangle([30, 158, 790, 193], fill=(230, 235, 240))
    draw.text((45, 166), "生效日期", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((165, 166), "退保日期", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((285, 166), "投保單位名稱", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((555, 166), "投保薪資 (TWD)", fill=(20, 20, 20), font=FONT_TEXT)
    draw.text((700, 166), "異動原因", fill=(20, 20, 20), font=FONT_TEXT)

    rows = [
        ("114/01/01", "在保中", company_name, f"{salary:,}", "調薪"),
        ("113/05/10", "113/12/31", company_name, f"{int(salary*0.9):,}", "調薪"),
        ("111/08/15", "113/05/10", company_name, f"{int(salary*0.8):,}", "新進加保")
    ]

    y = 208
    for dt_in, dt_out, comp, sal_val, reason in rows:
        draw.text((45, y), dt_in, fill=(40, 40, 40), font=FONT_TEXT)
        draw.text((165, y), dt_out, fill=(40, 40, 40), font=FONT_TEXT)
        draw.text((285, y), comp, fill=(40, 40, 40), font=FONT_TEXT)
        draw.text((565, y), sal_val, fill=(0, 90, 40), font=FONT_TEXT)
        draw.text((700, y), reason, fill=(60, 60, 60), font=FONT_TEXT)
        draw.line([30, y + 26, 790, y + 26], fill=(225, 225, 225), width=1)
        y += 40

    draw.text((35, 445), "僅供 G3《智慧財力核實與授信風險初審系統》期末專題測試使用 (合成測試樣本)", fill=(140, 140, 140), font=FONT_SMALL)

    if is_blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    img.save(os.path.join(OUTPUT_DIR, filename), "PNG")


# =====================================================================
# 批次生成 5 位申貸人 (完整姓名、完整10碼身分證、完整14碼帳號) x 4 份 = 20 份
# =====================================================================

applicants = [
    {
        "name": "王志明",
        "id": "A123456789",
        "account": "013-038-50192847",
        "bank": "國泰世華商業銀行",
        "comp": "逢甲智慧雲端科技股份有限公司",
        "tax_id": "84521903",
        "sal": 65000,
        "debt": False,
        "blur": False,
        "tag": "normal"
    },
    {
        "name": "陳俊豪",
        "id": "B124839201",
        "account": "822-104-54028193",
        "bank": "中國信託商業銀行",
        "comp": "大台中精密工業股份有限公司",
        "tax_id": "52910482",
        "sal": 50000,
        "debt": False,
        "blur": False,
        "tag": "mismatch"
    },
    {
        "name": "林雅婷",
        "id": "F225910384",
        "account": "012-710-16804921",
        "bank": "台北富邦商業銀行",
        "comp": "星辰數位金融服務股份有限公司",
        "tax_id": "24819305",
        "sal": 58000,
        "debt": True,
        "blur": False,
        "tag": "debt"
    },
    {
        "name": "黃冠宇",
        "id": "D122048195",
        "account": "808-052-94018273",
        "bank": "玉山商業銀行",
        "comp": "中科智慧系統股份有限公司",
        "tax_id": "90148276",
        "sal": 45000,
        "debt": False,
        "blur": True,
        "tag": "blur"
    },
    {
        "name": "張心怡",
        "id": "E223918472",
        "account": "812-201-00491825",
        "bank": "台新國際商業銀行",
        "comp": "文華創意行銷股份有限公司",
        "tax_id": "73829104",
        "sal": 52000,
        "debt": False,
        "blur": False,
        "tag": "low_conf"
    }
]

print("🚀 開始生成 20 份完整欄位合成中文財力證明檔案...")

for i, app in enumerate(applicants, 1):
    p_name = app["name"]
    p_id = app["id"]
    p_acc = app["account"]
    p_bank = app["bank"]
    p_comp = app["comp"]
    p_tax_id = app["tax_id"]
    p_sal = app["sal"]
    p_debt = app["debt"]
    p_blur = app["blur"]
    p_tag = app["tag"]

    draw_passbook(f"Case{i}_01_{p_name}_薪轉存摺_202609_{p_tag}.png", p_name, p_id, p_acc, p_bank, p_comp, p_sal, p_debt, p_blur)
    draw_passbook(f"Case{i}_02_{p_name}_薪轉存摺_202610_{p_tag}.png", p_name, p_id, p_acc, p_bank, p_comp, p_sal, p_debt, p_blur)
    draw_tax(f"Case{i}_03_{p_name}_年度扣繳憑單_{p_tag}.png", p_name, p_id, p_comp, p_tax_id, p_sal, p_blur)
    draw_labor(f"Case{i}_04_{p_name}_勞保投保明細_{p_tag}.png", p_name, p_id, p_comp, p_sal, p_blur)

print(f"✅ 成功生成 20 份完整資料合成檔案於資料夾: {OUTPUT_DIR}/")