# -*- coding: utf-8 -*-
"""
Identificador de TEXTO em PDFs focado em 'LOG . KHMS', com:
- Extração textual direta (PyMuPDF) + regex tolerante (exige separador entre LOG e KHMS)
- OCR como fallback (para PDF imagem) com PSM 6 e 4
- (Opcional) pipeline de matching preservado para debug (não define classificação)
- Otimizações de performance (downscale, early-exit e time budget no matching)
- Saída CSV e cópia para subpastas 'com_texto' e 'sem_texto'
- Dump opcional do texto extraído por página (--dump-text)

Autor: adaptado para Jhonkysmar (Kraft Heinz)
"""

import os
import sys
import csv
import shutil
import argparse
from pathlib import Path
from typing import Tuple, Optional, List

# Compat: Literal (Python < 3.8)
try:
    from typing import Literal
except Exception:
    from typing_extensions import Literal

import time
import re
import unicodedata

import fitz  # PyMuPDF
import cv2
import numpy as np


# =========================
#   PARÂMETROS PADRÃO
# =========================
DEFAULT_ONEDRIVE_PASTA = Path(r"C:\Users\GFN9476\OneDrive - KraftHeinz\FLUXOSSS")
DEFAULT_IMAGEM_REFERENCIA = "carimbo_khms.png"  # mantido só para debug visual
DEFAULT_BUSCAR_EM_SUBPASTAS = True

# Subpastas para classificação textual
DEFAULT_SUBPASTA_COM = "com_texto"
DEFAULT_SUBPASTA_SEM = "sem_texto"

# ROI pode ser: "bottom_left", "bottom_right", "top_left", "top_right", "bottom_band" ou "all"
DEFAULT_ROI_CANTOS = ["bottom_band"]
# Para cantos: (largura, altura); para "bottom_band" usa 100% largura e só a altura.
DEFAULT_ROI_FRAC = (0.30, 0.22)

# DPI (OCR se beneficia de 360~420)
DEFAULT_RENDER_DPI = 420

# Escalas/ângulos do matching (apenas debug; não define classificação)
DEFAULT_SCALES = [0.35, 0.45, 0.55, 0.65, 0.75, 0.90, 1.00, 1.10, 1.25, 1.40, 1.55]
DEFAULT_ANGLES = [-7, -5, -3, 0, 3, 5, 7]

DEFAULT_LIMIAR = 0.82
DEFAULT_PAGINAS: Literal["first", "all"] = "first"

DEFAULT_SALVAR_DEBUG = True
DEFAULT_PASTA_DEBUG = "debug_out"
DEFAULT_SALVAR_PATCHES = False

DEFAULT_USAR_ORB_FALLBACK = True
DEFAULT_ORB_MIN_INLIERS = 6
DEFAULT_ORB_LOWES_RATIO = 0.80

# OCR ligado (texto puro)
DEFAULT_USAR_OCR = True

DEFAULT_GERAR_CSV = True

# Validadores (apenas debug do matching)
DEFAULT_BBOX_MIN_FRAC = 0.001
DEFAULT_BBOX_MAX_FRAC = 0.20
DEFAULT_RATIO_MIN = 0.4
DEFAULT_RATIO_MAX = 4.0
DEFAULT_EDGE_MIN = 0.002
DEFAULT_EDGE_MAX = 0.40

# Anti-linhas
DEFAULT_REMOVER_LINHAS = False
DEFAULT_MIN_LEN_FRAC_LINHA = 0.22


# =========================
#   CLI
# =========================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Identificador de TEXTO em PDFs (alvo default: 'LOG . KHMS').")
    p.add_argument("--base", type=Path, default=DEFAULT_ONEDRIVE_PASTA, help="Pasta base com PDFs.")
    p.add_argument("--referencia", type=str, default=DEFAULT_IMAGEM_REFERENCIA, help="(Opcional) imagem/PDF de referência para debug visual.")
    p.add_argument("--buscar-subpastas", dest="buscar_subpastas", action="store_true", help="Buscar referência em subpastas.")
    p.add_argument("--no-buscar-subpastas", dest="buscar_subpastas", action="store_false", help="Não buscar referência em subpastas.")
    p.set_defaults(buscar_subpastas=DEFAULT_BUSCAR_EM_SUBPASTAS)

    # TEXTO ALVO
    p.add_argument("--alvo-texto", type=str, default="LOG . KHMS",
                   help="Texto alvo a identificar no conteúdo do PDF (exige separador entre LOG e KHMS).")
    p.add_argument("--permitir-os", action="store_true",
                   help="Aceitar 'OS' opcional entre o separador e 'KHMS' (ex.: 'LOG . OS KHMS').")
    p.add_argument("--tolerante-letras", action="store_true", default=True,
                   help="Permitir letras com espaços finos (ex.: 'L O G').")
    p.add_argument("--dump-text", action="store_true",
                   help="Salvar o texto extraído de cada página em arquivos na pasta de debug.")

    # ROI / Render
    p.add_argument("--roi-cantos", type=str, default=",".join(DEFAULT_ROI_CANTOS),
                   help='Cantos/faixa: "bottom_left", "bottom_right", "top_left", "top_right", "bottom_band" ou "all".')
    p.add_argument("--roi-frac", type=str, default=f"{DEFAULT_ROI_FRAC[0]},{DEFAULT_ROI_FRAC[1]}",
                   help="Frações (largura,altura) da ROI p/ cantos. Para bottom_band, usa só a altura. Ex.: 0.30,0.22")
    p.add_argument("--dpi", type=int, default=DEFAULT_RENDER_DPI, help="DPI de renderização do PDF.")

    # Matching (debug apenas; não define classificação)
    p.add_argument("--limiar", type=float, default=DEFAULT_LIMIAR, help="Limiar do template matching (debug).")
    p.add_argument("--paginas", type=str, choices=["first", "all"], default=DEFAULT_PAGINAS, help="Analisar só a primeira página ou todas.")
    p.add_argument("--scales", type=str, default=",".join(map(str, DEFAULT_SCALES)), help="Escalas do template, separadas por vírgula (debug).")
    p.add_argument("--angles", type=str, default=",".join(map(str, DEFAULT_ANGLES)), help="Ângulos (graus), separados por vírgula (debug).")
    p.add_argument("--tm-method", type=str, choices=["CCORR_NORMED", "CCOEFF_NORMED", "SQDIFF_NORMED"], default="SQDIFF_NORMED")

    # Debug / ORB / OCR
    p.add_argument("--debug", action="store_true", default=DEFAULT_SALVAR_DEBUG, help="Salvar imagens de debug com ROI/bbox/score.")
    p.add_argument("--debug-patches", action="store_true", default=DEFAULT_SALVAR_PATCHES, help="Salvar recortes de ROI e do patch da bbox.")
    p.add_argument("--pasta-debug", type=str, default=DEFAULT_PASTA_DEBUG, help="Pasta para saída de debug.")
    p.add_argument("--orb", action="store_true", default=DEFAULT_USAR_ORB_FALLBACK, help="Usar ORB como confirmação (debug).")
    p.add_argument("--orb-inliers", type=int, default=DEFAULT_ORB_MIN_INLIERS, help="Mínimo de inliers no ORB (debug).")
    p.add_argument("--orb-ratio", type=float, default=DEFAULT_ORB_LOWES_RATIO, help="Lowe's ratio do ORB FLANN (debug).")
    p.add_argument("--ocr", action="store_true", default=DEFAULT_USAR_OCR, help="Usar OCR como fallback textual (PDF imagem).")

    # CSV / Subpastas
    p.add_argument("--csv", action="store_true", default=DEFAULT_GERAR_CSV, help="Gerar CSV de classificação.")
    p.add_argument("--subpasta-com", type=str, default=DEFAULT_SUBPASTA_COM, help="Subpasta para PDFs COM TEXTO.")
    p.add_argument("--subpasta-sem", type=str, default=DEFAULT_SUBPASTA_SEM, help="Subpasta para PDFs SEM TEXTO.")

    # Validadores (apenas para debug visual)
    p.add_argument("--bbox-min-frac", type=float, default=DEFAULT_BBOX_MIN_FRAC, help="Área mínima relativa da bbox (debug).")
    p.add_argument("--bbox-max-frac", type=float, default=DEFAULT_BBOX_MAX_FRAC, help="Área máxima relativa da bbox (debug).")
    p.add_argument("--ratio-min", type=float, default=DEFAULT_RATIO_MIN, help="Razão w/h mínima (debug).")
    p.add_argument("--ratio-max", type=float, default=DEFAULT_RATIO_MAX, help="Razão w/h máxima (debug).")
    p.add_argument("--edge-min", type=float, default=DEFAULT_EDGE_MIN, help="Densidade de bordas mínima (debug).")
    p.add_argument("--edge-max", type=float, default=DEFAULT_EDGE_MAX, help="Densidade de bordas máxima (debug).")

    # Anti-linhas
    p.add_argument("--remover-linhas", dest="remover_linhas", action="store_true", help="Remover linhas horizontais longas na ROI.")
    p.add_argument("--no-remover-linhas", dest="remover_linhas", action="store_false", help="Não remover linhas horizontais longas.")
    p.set_defaults(remover_linhas=DEFAULT_REMOVER_LINHAS)
    p.add_argument("--min-linha-frac", type=float, default=DEFAULT_MIN_LEN_FRAC_LINHA, help="Fração mínima de largura p/ detectar linha longa.")

    # Preset rápido
    p.add_argument("--fast", action="store_true", help="Modo rápido (reduz DPI/ângulos/escalas no matching de debug).")

    return p.parse_args()


# =========================
#   SUPORTE (texto)
# =========================
def _normalize_text(s: str) -> str:
    """Normaliza para maiúsculas, remove acentos e comprime espaços múltiplos."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.upper()
    s = re.sub(r"\s+", " ", s)
    return s


def _token_flex(token: str) -> str:
    """Permite letras com espaços finos entre si: L\\s*O\\s*G."""
    return r"\s*".join(list(re.escape(token.upper())))


def _build_pattern_from_target(target: str, permitir_os: bool, tolerante_letras: bool) -> re.Pattern:
    """
    Constrói regex tolerante para 'LOG . KHMS':
    - Exige separador entre LOG e KHMS (aceita '.', '·', '•', ':')
    - Espaços opcionais ao redor do separador
    - Opcional: 'OS' entre separador e KHMS (via permitir_os)
    - Opcional: letras com espaços finos (via tolerante_letras)
    - Aceita ']' final opcional (OCR às vezes injeta)
    """
    sep = r"[\.\·:•]"  # separadores mais comuns em PDFs
    if tolerante_letras:
        LOG = _token_flex("LOG")
        KHMS = _token_flex("KHMS")
    else:
        LOG = r"LOG"
        KHMS = r"KHMS"

    meio = rf"\s*{sep}\s*"
    if permitir_os:
        meio += r"(?:OS\s+)?"

    pattern_str = rf"{LOG}{meio}{KHMS}\]?"
    return re.compile(pattern_str, flags=re.IGNORECASE | re.DOTALL)


def texto_alvo_no_pdf(pdf: Path, alvo_texto: str, paginas: Literal["first", "all"],
                      permitir_os: bool, tolerante_letras: bool, dump_text: bool, pasta_debug: Path) -> bool:
    """Procura o texto alvo diretamente no conteúdo textual do PDF (mais rápido e robusto)."""
    pattern = _build_pattern_from_target(alvo_texto, permitir_os, tolerante_letras)
    try:
        with fitz.open(pdf) as doc:
            indices = [0] if paginas == "first" else list(range(len(doc)))
            if dump_text:
                pasta_debug.mkdir(exist_ok=True, parents=True)
                dump_path = pasta_debug / f"{pdf.stem}_texto_extraido.txt"
                with open(dump_path, "w", encoding="utf-8", newline="") as f:
                    for i in indices:
                        raw = doc[i].get_text("text") or ""
                        f.write(f"\n--- PAGINA {i+1} ---\n{raw}\n")
            for i in indices:
                raw = doc[i].get_text("text") or ""
                if not raw:
                    continue
                norm = _normalize_text(raw)
                if pattern.search(norm):
                    return True
    except Exception as e:
        print(f"[AVISO] Extração de texto falhou em '{pdf.name}': {e}")
    return False


# =========================
#   SUPORTE (ROI / imagem)
# =========================
def str_list_to_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def preparar_cantos(arg: str) -> List[str]:
    arg = arg.strip().lower()
    if arg == "all":
        return ["bottom_left", "bottom_right", "top_left", "top_right", "bottom_band"]
    cantos = [x.strip().lower() for x in arg.split(",") if x.strip()]
    valid = {"bottom_left", "bottom_right", "top_left", "top_right", "bottom_band"}
    return [c for c in cantos if c in valid] or ["bottom_band"]


def garantir_pastas_saida(base: Path, sub_com: str, sub_sem: str) -> Tuple[Path, Path]:
    pasta_com = base / sub_com
    pasta_sem = base / sub_sem
    pasta_com.mkdir(exist_ok=True)
    pasta_sem.mkdir(exist_ok=True)
    return pasta_com, pasta_sem


def pixmap_to_bgr(pix: fitz.Pixmap) -> np.ndarray:
    if pix.alpha:
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def autocrop_template_bgr(img: np.ndarray, tol: int = 240) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray < tol).astype(np.uint8) * 255
    if cv2.countNonZero(mask) < 10:
        return img
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(np.vstack(cnts))
    return img[y:y + h, x:x + w]


def carregar_referencia(path_ref: Path) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Mantido apenas para debug visual do matching."""
    if not path_ref.exists():
        return None, f"Arquivo de referência não encontrado: {path_ref}"

    def _leve_contraste_bgr(img_bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g = clahe.apply(g)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    ext = path_ref.suffix.lower()
    if ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        img = cv2.imread(str(path_ref), cv2.IMREAD_COLOR)
        if img is None:
            return None, f"Falha ao carregar imagem de referência: {path_ref.name}"
        img = autocrop_template_bgr(img, tol=240)
        img = _leve_contraste_bgr(img)
        if img.shape[1] < 100:
            img = cv2.resize(img, (img.shape[1]*2, img.shape[0]*2), cv2.INTER_CUBIC)
        return img, None

    if ext == ".pdf":
        try:
            with fitz.open(path_ref) as doc:
                page0 = doc[0]
                pix = page0.get_pixmap(dpi=DEFAULT_RENDER_DPI, alpha=False)
                img = pixmap_to_bgr(pix)
                img = autocrop_template_bgr(img, tol=240)
                img = _leve_contraste_bgr(img)
                return img, None
        except Exception as e:
            return None, f"Falha ao abrir PDF de referência: {e}"

    return None, f"Extensão não suportada para referência: {ext}"


# =========================
#   PRÉ-PROCESSAMENTOS (bordas, binarização)
# =========================
def to_edges(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    v = np.median(blur)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    if lower >= upper:
        lower = max(0, upper - 10)
    edges = cv2.Canny(blur, lower, upper)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges = cv2.dilate(edges, kern, iterations=1)
    return edges


def remover_linhas_horizontais(gray: np.ndarray, min_len_frac: float = 0.25) -> np.ndarray:
    h, w = gray.shape[:2]
    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 7)
    tam = max(10, int(w * min_len_frac))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tam, 1))
    linhas = cv2.morphologyEx(binv, cv2.MORPH_OPEN, kernel, iterations=1)
    sem_linhas = cv2.bitwise_and(binv, cv2.bitwise_not(linhas))
    cleaned = cv2.bitwise_not(sem_linhas)
    cleaned = cv2.bitwise_and(cleaned, gray)
    return cleaned


def binarizar_texto(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    binv = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 7)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binv = cv2.morphologyEx(binv, cv2.MORPH_OPEN, kern, iterations=1)
    return binv  # texto=255, fundo=0


# =========================
#   VALIDADORES (apenas p/ debug do matching)
# =========================
def bbox_valido(
    roi_gray: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    min_frac: float,
    max_frac: float,
    ratio_min: float,
    ratio_max: float,
    edge_min: float,
    edge_max: float,
) -> bool:
    if bbox is None:
        return False
    H, W = roi_gray.shape[:2]
    x, y, w, h = bbox
    if w < 6 or h < 6:
        return False
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return False

    area_roi = H * W
    frac = (w * h) / max(1, area_roi)
    if not (min_frac <= frac <= max_frac):
        return False

    ratio = w / float(h)
    if not (ratio_min <= ratio <= ratio_max):
        return False

    patch = roi_gray[y:y + h, x:x + w]
    edges = to_edges(patch)
    densidade = cv2.countNonZero(edges) / max(1, (w * h))
    if not (edge_min <= densidade <= edge_max):
        return False

    return True


# =========================
#   UTILS (geom)
# =========================
def rotate_keep(img: np.ndarray, ang: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=0)


def _downscale_if_large(img_gray: np.ndarray, max_w: int = 1500) -> Tuple[np.ndarray, float]:
    h, w = img_gray.shape[:2]
    if w <= max_w:
        return img_gray, 1.0
    scale = max_w / float(w)
    img_small = cv2.resize(img_gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img_small, scale


def _rescale_bbox(b: Optional[Tuple[int, int, int, int]], scale: float) -> Optional[Tuple[int, int, int, int]]:
    if not b or scale == 1.0:
        return b
    x, y, w, h = b
    inv = 1.0 / scale
    return (int(round(x * inv)), int(round(y * inv)), int(round(w * inv)), int(round(h * inv)))


# =========================
#   MATCHINGS (apenas p/ debug; não define classificação)
# =========================
def best_match_duplo(
    roi_gray: np.ndarray,
    tpl_gray: np.ndarray,
    scales: List[float],
    angles: List[float],
    early_exit_at: float = 0.93,
    max_seconds: float = 0.50,
) -> Tuple[float, Optional[Tuple[int, int, int, int]], float]:
    start = time.perf_counter()

    roi_e = to_edges(roi_gray)
    tpl_e = to_edges(tpl_gray)

    RH, RW = roi_e.shape
    best_sdiff = -1.0
    best_box = None

    for ang in angles:
        t_rot = rotate_keep(tpl_e, ang)

        broke_outer = False
        for s in scales:
            if (time.perf_counter() - start) > max_seconds:
                broke_outer = True
                break

            th = int(t_rot.shape[0] * s)
            tw = int(t_rot.shape[1] * s)
            if th < 6 or tw < 6 or th > RH or tw > RW:
                continue

            t_rs = cv2.resize(t_rot, (tw, th),
                              interpolation=cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_AREA)

            res = cv2.matchTemplate(roi_e, t_rs, cv2.TM_SQDIFF_NORMED)
            min_val, _, min_loc, _ = cv2.minMaxLoc(res)
            score = 1.0 - float(min_val)

            if score > best_sdiff:
                best_sdiff = score
                best_box = (int(min_loc[0]), int(min_loc[1]), tw, th)

                if best_sdiff >= early_exit_at:
                    broke_outer = True
                    break

        if broke_outer:
            break

    best_ccoeff = 0.0
    if best_box is not None:
        bx, by, bw, bh = best_box
        roi_patch = roi_gray[by:by+bh, bx:bx+bw]
        tpl_resz = cv2.resize(tpl_gray, (bw, bh),
                              interpolation=cv2.INTER_AREA if bw < tpl_gray.shape[1] else cv2.INTER_CUBIC)
        try:
            res2 = cv2.matchTemplate(roi_patch, tpl_resz, cv2.TM_CCOEFF_NORMED)
            _, best_ccoeff, _, _ = cv2.minMaxLoc(res2)
            best_ccoeff = float(best_ccoeff)
        except Exception:
            best_ccoeff = 0.0

    return (best_sdiff if best_sdiff is not None else 0.0), best_box, best_ccoeff


def binary_match_ccoeff(
    roi_gray: np.ndarray,
    tpl_gray: np.ndarray,
    scales: List[float],
    angles: List[float],
) -> Tuple[float, Optional[Tuple[int, int, int, int]]]:
    roi_b = binarizar_texto(roi_gray)
    tpl_b = binarizar_texto(tpl_gray)

    RH, RW = roi_b.shape
    best, best_box = -1.0, None

    angles_try = angles if len(angles) <= 5 else [-5, -3, 0, 3, 5]
    for ang in angles_try:
        t_rot = rotate_keep(tpl_b, ang)
        for s in scales:
            th = int(t_rot.shape[0] * s)
            tw = int(t_rot.shape[1] * s)
            if th < 6 or tw < 6 or th > RH or tw > RW:
                continue
            t_rs = cv2.resize(t_rot, (tw, th), interpolation=cv2.INTER_AREA if s <= 1.0 else cv2.INTER_CUBIC)
            res = cv2.matchTemplate(roi_b, t_rs, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            sc = float(max_val)
            if sc > best:
                best = sc
                best_box = (int(max_loc[0]), int(max_loc[1]), tw, th)
    return (best if best is not None else 0.0), best_box


# =========================
#   ORB (debug)
# =========================
def orb_fallback(
    roi_gray: np.ndarray,
    tpl_gray: np.ndarray,
    min_inliers: int,
    lowe_ratio: float
) -> bool:
    orb = cv2.ORB_create(1500)
    kp1, d1 = orb.detectAndCompute(tpl_gray, None)
    kp2, d2 = orb.detectAndCompute(roi_gray, None)
    if d1 is None or d2 is None:
        return False
    index_params = dict(algorithm=6, table_number=12, key_size=20, multi_probe_level=2)
    search_params = dict(checks=64)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(d1, d2, 2)

    good = []
    for m_n in matches:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < lowe_ratio * n.distance:
            good.append(m)

    return len(good) >= min_inliers


# =========================
#   OCR (confirma TEXTO: LOG . KHMS)
# =========================
def ocr_confirma_texto(roi_bgr: np.ndarray, alvo_texto: str, permitir_os: bool, tolerante_letras: bool) -> bool:
    """OCR -> normaliza -> aplica regex tolerante (exige separador entre LOG e KHMS)."""
    try:
        import pytesseract
        # Se o Tesseract não estiver no PATH:
        # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    except Exception:
        return False

    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.5 if max(g.shape) < 1500 else 1.2
    g = cv2.resize(g, (int(g.shape[1]*scale), int(g.shape[0]*scale)), interpolation=cv2.INTER_CUBIC)
    g = cv2.bilateralFilter(g, 5, 15, 15)
    binp = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 5)

    pattern = _build_pattern_from_target(alvo_texto, permitir_os, tolerante_letras)
    # Testa dois PSMs (6 e 4) para maior robustez
    for psm in (6, 4):
        cfg = f"--oem 3 --psm {psm}"
        try:
            txt = pytesseract.image_to_string(binp, lang="eng", config=cfg)
        except Exception:
            txt = ""
        norm = _normalize_text(txt)
        if pattern.search(norm):
            return True
    return False


# =========================
#   GEOMETRIA / ROI
# =========================
def recortar_roi(img: np.ndarray, canto: str, frac: Tuple[float, float]) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = img.shape[:2]
    rw = int(w * frac[0])
    rh = int(h * frac[1])

    if canto == "bottom_left":
        return img[h - rh:h, 0:rw], (0, h - rh)
    if canto == "bottom_right":
        return img[h - rh:h, w - rw:w], (w - rw, h - rh)
    if canto == "top_left":
        return img[0:rh, 0:rw], (0, 0)
    # top_right
    return img[0:rh, w - rw:w], (w - rw, 0)


# =========================
#   DETECÇÃO NO PDF (TEXTO)
# =========================
def tem_texto_no_pdf(
    pdf: Path,
    ref_img: Optional[np.ndarray],
    cantos: List[str],
    roi_frac: Tuple[float, float],
    dpi: int,
    limiar: float,
    scales: List[float],
    angles: List[float],
    tm_method: str,
    salvar_debug: bool,
    pasta_debug: Path,
    salvar_patches: bool,
    usar_orb: bool,
    orb_inliers: int,
    orb_ratio: float,
    usar_ocr: bool,
    paginas: Literal["first", "all"],
    # validadores (apenas debug)
    bbox_min_frac: float,
    bbox_max_frac: float,
    ratio_min: float,
    ratio_max: float,
    edge_min: float,
    edge_max: float,
    # anti-linhas
    remover_linhas: bool = DEFAULT_REMOVER_LINHAS,
    min_len_frac: float = DEFAULT_MIN_LEN_FRAC_LINHA,
    # TEXTO alvo
    alvo_texto: str = "LOG . KHMS",
    permitir_os: bool = False,
    tolerante_letras: bool = True,
    dump_text: bool = False,
) -> Tuple[bool, float]:
    """
    Retorna True APENAS se o TEXTO for encontrado:
      1) Extração textual direta (rápida)
      2) OCR (fallback, ROI)
    Matching por imagem é preservado APENAS para fins de debug e não determina classificação positiva.
    """
    # 0) DETECÇÃO TEXTUAL DIRETA (rápida e robusta):
    if texto_alvo_no_pdf(pdf, alvo_texto=alvo_texto, paginas=paginas,
                         permitir_os=permitir_os, tolerante_letras=tolerante_letras,
                         dump_text=dump_text, pasta_debug=pasta_debug):
        return True, 0.95  # score simbólico

    # 1) Fallback OCR por ROI (evita renderizar a página inteira alto DPI sem necessidade)
    try:
        with fitz.open(pdf) as doc:
            page_indices = [0] if paginas == "first" else list(range(len(doc)))

            for p in page_indices:
                pix = doc[p].get_pixmap(dpi=dpi, alpha=False)
                page_bgr = pixmap_to_bgr(pix)
                Hpg, Wpg = page_bgr.shape[:2]

                for canto in cantos:
                    # ROI
                    if canto == "bottom_band":
                        rh = int(Hpg * roi_frac[1])
                        y0 = Hpg - rh
                        roi = page_bgr[y0:Hpg, 0:Wpg]
                        x0 = 0
                    else:
                        roi, (x0, y0) = recortar_roi(page_bgr, canto, roi_frac)

                    # OCR direto na ROI
                    if usar_ocr and ocr_confirma_texto(roi, alvo_texto, permitir_os, tolerante_letras):
                        if salvar_debug:
                            dbg = page_bgr.copy()
                            cv2.rectangle(dbg, (x0, y0), (x0 + roi.shape[1], y0 + roi.shape[0]), (0, 200, 255), 2)
                            cv2.putText(dbg, f"{canto} OCR_OK", (x0 + 6, y0 + 22),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                            pasta_debug.mkdir(exist_ok=True, parents=True)
                            out_name = f"{pdf.stem}_p{p+1}_{canto}_OCR.jpg"
                            cv2.imwrite(str(pasta_debug / out_name), dbg)
                        return True, 0.90

                    # ====== (Opcional) Matching por imagem - APENAS PARA DEBUG ======
                    if ref_img is not None and salvar_debug:
                        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        roi_gray_in = remover_linhas_horizontais(roi_gray, min_len_frac) if remover_linhas else roi_gray

                        # Downscale adaptativo para acelerar matching (debug)
                        roi_gray_small, scale_roi = _downscale_if_large(roi_gray_in, max_w=1500)

                        # Try matching principal (debug)
                        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
                        score, bbox, score_cc = best_match_duplo(roi_gray_small, ref_gray, scales, angles)
                        bbox = _rescale_bbox(bbox, scale_roi)

                        # Debug visual do matching
                        dbg = page_bgr.copy()
                        cv2.rectangle(dbg, (x0, y0), (x0 + roi.shape[1], y0 + roi.shape[0]), (255, 0, 0), 2)
                        if bbox:
                            bx, by, bw, bh = bbox
                            cor = (0, 255, 0) if (score >= limiar and score_cc >= 0.30) else (0, 0, 255)
                            cv2.rectangle(dbg, (x0 + bx, y0 + by), (x0 + bx + bw, y0 + by + bh), cor, 2)
                            txt = f"{canto} s:{score:.3f} c:{score_cc:.2f}"
                            cv2.putText(dbg, txt, (x0 + bx, max(0, y0 + by - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
                        else:
                            cv2.putText(dbg, f"{canto} s:{score:.3f}", (x0 + 4, y0 + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        pasta_debug.mkdir(exist_ok=True, parents=True)
                        out_name = f"{pdf.stem}_p{p+1}_{canto}_DBG.jpg"
                        cv2.imwrite(str(pasta_debug / out_name), dbg)

                        if salvar_patches and bbox:
                            bx, by, bw, bh = bbox
                            patch = roi[by:by + bh, bx:bx + bw]
                            cv2.imwrite(str(pasta_debug / f"{pdf.stem}_p{p+1}_{canto}_patch.jpg"), patch)
                    # ================================================================

    except Exception as e:
        print(f"[ERRO] Falha ao processar '{pdf.name}': {e}")
        return False, 0.0

    # Se chegou aqui, não encontrou TEXTO
    return False, 0.0


# =========================
#   MAIN
# =========================
def main():
    args = parse_args()

    # Preset rápido (impacta matching de debug)
    if args.fast:
        args.dpi = min(args.dpi, 360)
        args.scales = "0.90,1.00,1.10"
        args.angles = "-3,0,3"

    base: Path = args.base
    if not base.exists():
        print(f"ERRO: Pasta base não existe: {base}")
        sys.exit(1)

    # Pastas de saída
    pasta_com, pasta_sem = garantir_pastas_saida(base, args.subpasta_com, args.subpasta_sem)
    pasta_debug = base / args.pasta_debug

    # Resolver cantos e ROI
    cantos = preparar_cantos(args.roi_cantos)
    roi_frac_vals = str_list_to_floats(args.roi_frac)
    if len(roi_frac_vals) != 2:
        print("ERRO: --roi-frac deve ter 2 números: largura,altura (ex.: 0.30,0.22)")
        sys.exit(1)
    roi_frac = (roi_frac_vals[0], roi_frac_vals[1])

    # Scales e angles (para debug de matching)
    scales = str_list_to_floats(args.scales)
    angles = str_list_to_floats(args.angles)

    # Alvo textual e flags
    alvo_texto = args.alvo_texto
    permitir_os = bool(args.permitir_os)
    tolerante_letras = bool(args.tolerante_letras)
    dump_text = bool(args.dump_text)

    # (Opcional) Carregar referência para debug visual (não influencia na classificação)
    ref_path: Optional[Path] = None
    ref_candidate = Path(args.referencia)
    if ref_candidate.exists():
        ref_path = ref_candidate
        print(f"[OK] Referência para debug encontrada (fornecida): {ref_path}")
    else:
        # tenta localizar automaticamente (opcional)
        def auto_localizar_referencia(base: Path, nome_config: str, buscar_subpastas: bool = True) -> Optional[Path]:
            candidato = base / nome_config
            if candidato.exists():
                print(f"[OK] Referência localizada (configurada): {candidato}")
                return candidato
            candidatos = []
            iterador = base.rglob("*") if args.buscar_subpastas else base.glob("*")
            for p in iterador:
                if not p.is_file():
                    continue
                if p.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pdf"]:
                    continue
                nm = p.name.lower()
                score = 0
                if "carimbo" in nm or "stamp" in nm:
                    score += 3
                if "log" in nm:
                    score += 2
                if "khms" in nm:
                    score += 2
                if Path(nome_config).stem.lower() in nm:
                    score += 2
                if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]:
                    score += 1
                candidatos.append((score, p))
            if not candidatos:
                return None
            candidatos.sort(key=lambda x: (x[0], x[1].stat().st_mtime), reverse=True)
            escolhido = candidatos[0][1]
            print(f"[OK] Referência para debug localizada automaticamente: {escolhido}")
            return escolhido

        ref_path = auto_localizar_referencia(base, args.referencia, buscar_subpastas=args.buscar_subpastas)

    ref_img = None
    if ref_path is not None:
        ref_img, erro_ref = carregar_referencia(ref_path)
        if ref_img is None:
            print(f"[AVISO] Não foi possível carregar referência para debug: {erro_ref}")

    # Listar PDFs (ignora a própria referência se for .pdf)
    pdfs = [
        f for f in base.iterdir()
        if f.is_file()
        and f.suffix.lower() == ".pdf"
        and (ref_path is None or f.name != ref_path.name)
    ]
    pdfs.sort(key=lambda p: p.name.lower())

    print(f"Total de PDFs: {len(pdfs)}")
    resultados = []

    for i, pdf in enumerate(pdfs, start=1):
        print(f"[{i}/{len(pdfs)}] {pdf.name} … ", end="")
        try:
            ok, score = tem_texto_no_pdf(
                pdf=pdf,
                ref_img=ref_img,                 # apenas para debug visual
                cantos=cantos,
                roi_frac=roi_frac,
                dpi=args.dpi,
                limiar=args.limiar,
                scales=scales,
                angles=angles,
                tm_method=args.tm_method,
                salvar_debug=args.debug,
                pasta_debug=pasta_debug,
                salvar_patches=args.debug_patches,
                usar_orb=args.orb,
                orb_inliers=args.orb_inliers,
                orb_ratio=args.orb_ratio,
                usar_ocr=args.ocr,
                paginas=args.paginas,
                bbox_min_frac=args.bbox_min_frac,
                bbox_max_frac=args.bbox_max_frac,
                ratio_min=args.ratio_min,
                ratio_max=args.ratio_max,
                edge_min=args.edge_min,
                edge_max=args.edge_max,
                remover_linhas=args.remover_linhas,
                min_len_frac=args.min_linha_frac,
                alvo_texto=alvo_texto,
                permitir_os=permitir_os,
                tolerante_letras=tolerante_letras,
                dump_text=dump_text,
            )
            if ok:
                shutil.copy2(pdf, pasta_com / pdf.name)
                print(f"COM TEXTO ({score:.3f})")
                resultados.append((pdf.name, "COM_TEXTO", f"{score:.6f}"))
            else:
                shutil.copy2(pdf, pasta_sem / pdf.name)
                print(f"SEM TEXTO ({score:.3f})")
                resultados.append((pdf.name, "SEM_TEXTO", f"{score:.6f}"))
        except Exception as e:
            print(f"ERRO: {e}")
            resultados.append((pdf.name, "ERRO", "0"))

    if args.csv:
        csv_path = base / "resultado_classificacao.csv"
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["arquivo", "classificacao", "score"])
                w.writerows(resultados)
            print(f"\nCSV gerado em: {csv_path}")
        except Exception as e:
            print(f"\nNão foi possível gerar o CSV: {e}")

    print("\nFinalizado.")


if __name__ == "__main__":
    main()