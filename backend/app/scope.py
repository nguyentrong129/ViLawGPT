"""Conservative intent gate for non-ID searches. Threshold calibrated on synthetic dev only."""

import re
import unicodedata

THRESHOLD = 0.88

LEGAL = re.compile(
    r"\b(?:theo luat|phap luat quy dinh|theo quy dinh|trai luat|vi pham|bi phat|"
    r"duoc phep|co quyen|co nghia vu|trach nhiem|hop phap|trai phep|bat buoc|"
    r"dieu kien|che tai|can cu phap ly|boi thuong|duoc huong|co bi|"
    r"can tuan thu|phai tuan thu|co gia tri phap ly)\b"
)
TASK = re.compile(
    r"\b(?:viet|tao|thiet ke|soan|ve|lam|sang tac|goi y|de xuat|tim|lap|"
    r"kiem tra|dich|chuyen|doi|sua|cai|chinh|bat|tat|them|xoa|chen|in|tai|"
    r"luu|sao chep|nen|ghep|khoi phuc|dinh dang|can le|loc|sap xep|cach|huong dan)\b"
)
ARTIFACT = re.compile(
    r"\b(?:python|java|javascript|sql|excel|google sheets|word|powerpoint|"
    r"libreoffice|windows|linux|android|ios|pdf|docx|xlsx|phan mem|"
    r"chuong trinh may tinh|may in|may tinh|cong thuc|ham tinh|dinh dang|"
    r"phong chu|co chu|kieu chu|mau sac|bang mau|anh bia|hinh minh hoa|"
    r"slide|video|khau hieu|slogan|logo|kich ban|bai tho|truyen ngan|bai hat|"
    r"chinh ta|ngu phap|bieu do|loi chuc|chuc mung|sinh nhat|email tu dong|"
    r"sang tieng|ra tieng|qua tieng)\b"
)


def nonlegal_task(query):
    text = unicodedata.normalize("NFD", query.casefold().replace("đ", "d"))
    text = " ".join(
        re.findall(
            "[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))
        )
    )
    return bool(TASK.search(text) and ARTIFACT.search(text) and not LEGAL.search(text))


def should_refuse(query, similarity):
    return nonlegal_task(query) and similarity < THRESHOLD
