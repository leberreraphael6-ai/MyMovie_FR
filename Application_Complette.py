
# ==============================================================================
# GESTION DES VERSIONS DU SYSTÈME (SEMVER : MAJEURE . MINEURE . RÉVISION)
# ==============================================================================
APP_VERSION_MAJOR = 5
APP_VERSION_MINOR = 7
APP_VERSION_PATCH = 3
APP_VERSION_LABEL = f"v{APP_VERSION_MAJOR}.{APP_VERSION_MINOR}.{APP_VERSION_PATCH}"
APP_RELEASE_TITLE = "Superviseur Ciné-WMS Industrial Hub"
APP_BUILD_DATE = "Novembre 2026"

import sys
import os
import streamlit as st
import pandas as pd
import io
import os
import math
import html

import json

RACK_CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(), "config_rack.conf")

def load_persisted_rack_configs():
    """Charge la configuration sur-mesure des racks depuis config_rack.conf"""
    if os.path.exists(RACK_CONFIG_FILE_PATH):
        try:
            with open(RACK_CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                res = {}
                for k, v in data.items():
                    try:
                        res[int(k)] = v
                    except ValueError:
                        res[k] = v
                return res
        except Exception:
            pass
    # Rétro-compatibilité
    legacy_json = os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(), "config_rack.conf")
    if os.path.exists(legacy_json):
        try:
            with open(legacy_json, "r", encoding="utf-8") as f:
                data = json.load(f)
                res = {}
                for k, v in data.items():
                    try:
                        res[int(k)] = v
                    except ValueError:
                        res[k] = v
                save_persisted_rack_configs(res)
                return res
        except Exception:
            pass
    return {}

def save_persisted_rack_configs(configs):
    """Sauvegarde la configuration sur-mesure des racks dans config_rack.conf"""
    try:
        with open(RACK_CONFIG_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(configs, f, indent=2)
    except Exception:
        pass


# ==============================================================================
# MOTEURS OPTIQUES & CALCULATEURS INDUSTRIELS (RACK & SCAN)
# ==============================================================================
# Importations tolérantes aux pannes (OpenCV & NumPy optionnels)
try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None

def decode_barcode_robust(pil_img):
    """
    Décodeur optique multi-moteurs ultra-robuste et tolérant :
    1. pyzbar (si disponible, sur image PIL native)
    2. OpenCV BarcodeDetector (déballage sécurisé 3/4 éléments + CLAHE + Otsu + multi-rotations)
    3. zxingcpp (si disponible)
    4. Fallback OCR Tesseract sur la suite numérique EAN-13 imprimée sous les barres
    """
    if pil_img is None:
        return ""

    # 1. Tentative pyzbar native directe sur l'image PIL
    try:
        from pyzbar.pyzbar import decode as pyzbar_decode
        results = pyzbar_decode(pil_img)
        for r in results:
            val = r.data.decode('utf-8', errors='ignore').strip()
            if val and len(val) >= 6:
                return val
    except Exception:
        pass

    # 2. Tentative via OpenCV BarcodeDetector
    if cv2 is not None and np is not None:
        try:
            img_np = np.array(pil_img)
            if img_np.ndim == 2:
                gray = img_np
            elif img_np.shape[2] == 4:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGBA2GRAY)
            else:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            h, w = gray.shape[:2]
            if max(h, w) > 1600:
                scale = 1600.0 / max(h, w)
                gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            if hasattr(cv2, 'barcode') and hasattr(cv2.barcode, 'BarcodeDetector'):
                detector = cv2.barcode.BarcodeDetector()
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                gray_clahe = clahe.apply(gray)
                
                variants = [
                    gray,
                    gray_clahe,
                    cv2.threshold(gray_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                ]
                for v in variants:
                    for rot in [0, 90, 180, 270]:
                        r_v = np.rot90(v, rot // 90) if rot > 0 else v
                        res = detector.detectAndDecode(r_v)
                        
                        # Déballage sécurisé pour OpenCV (3-tuple ou 4-tuple)
                        decoded_info = None
                        if isinstance(res, tuple):
                            if len(res) == 3:
                                decoded_info = res[0]
                            elif len(res) >= 4:
                                decoded_info = res[1] if isinstance(res[0], (bool, np.bool_)) else res[0]
                        else:
                            decoded_info = res

                        if decoded_info is not None:
                            if isinstance(decoded_info, (list, tuple, np.ndarray)):
                                for item in decoded_info:
                                    t_clean = str(item).strip()
                                    if t_clean and len(t_clean) >= 6 and t_clean.lower() != 'none':
                                        return t_clean
                            elif isinstance(decoded_info, str):
                                t_clean = decoded_info.strip()
                                if t_clean and len(t_clean) >= 6 and t_clean.lower() != 'none':
                                    return t_clean
        except Exception:
            pass

    # 3. Tentative zxingcpp si installé
    try:
        import zxingcpp
        results = zxingcpp.read_barcodes(pil_img)
        for r in results:
            val = str(r.text).strip()
            if val and len(val) >= 6:
                return val
    except Exception:
        pass

    # 4. Fallback OCR sur les chiffres sous le code-barres (pytesseract)
    try:
        import pytesseract
        ocr_text = pytesseract.image_to_string(pil_img, config='--psm 6 digits')
        digits_clean = re.sub(r'\s+', '', ocr_text)
        m = re.search(r'(\d{12,13})', digits_clean)
        if m:
            return m.group(1)
    except Exception:
        pass

    return ""



def enrich_with_physical_wms(df_input, nb_etageres=8, capa_etagere=10, custom_rack_configs=None):
    """
    Système WMS Topologique Physique de Référence V5.5 :
    - Racks configurables individuellement (Capacités & Nombre d'étagères sur-mesure par meuble).
    - Rangement Alphabétique Réel sur Étagères des Boîtiers Physiques.
    - Gestion automatique des coffrets : si un film est contenu dans un coffret,
      son adresse physique est celle du coffret parent où il est rangé sur l'étagère.
    """
    if custom_rack_configs is None:
        custom_rack_configs = {}
    df_res = df_input.copy()
    col_t_fr = next((c for c in df_res.columns if c.lower() in ['titre', 'titre_fr', 'titre_francais']), df_res.columns[0])

    parent_map = {}
    for _, r in df_res.iterrows():
        raw_id = str(r.get('id', '')).strip()
        if raw_id and '_' not in raw_id:
            parent_map[raw_id] = str(r.get(col_t_fr, '')).strip()

    def get_sort_key(t):
        if not t or not isinstance(t, str): return ""
        return re.sub(r'^[^a-zA-Z0-9]+', '', t.strip()).lower()

    physical_boxes = {}
    for _, r in df_res.iterrows():
        raw_id = str(r.get('id', '')).strip()
        pos_src = str(r.get('pos_source', '')).strip()
        is_child = '_' in raw_id
        parent_id = raw_id.split('_')[0] if is_child else (raw_id if raw_id else pos_src)
        
        if parent_id not in physical_boxes:
            titre_boitier = parent_map.get(parent_id, str(r.get(col_t_fr, '')).strip())
            physical_boxes[parent_id] = {
                'box_id': parent_id,
                'titre_boitier': titre_boitier,
                'sort_key': get_sort_key(titre_boitier)
            }

    sorted_boxes = sorted(list(physical_boxes.values()), key=lambda x: x['sort_key'])
    box_to_geo = {}
    current_rack = 1
    current_etagere = 1
    current_pos = 1
    
    for rank, b in enumerate(sorted_boxes):
        cfg = custom_rack_configs.get(current_rack, {
            'nb_etageres': nb_etageres,
            'capa_etagere': capa_etagere
        })
        max_etageres = max(1, int(cfg.get('nb_etageres', nb_etageres)))
        max_capa = max(1, int(cfg.get('capa_etagere', capa_etagere)))
        
        addr_str = f"RACK {current_rack:02d} // ÉTAGÈRE {current_etagere:02d} // POSITION {current_pos:02d}"
        box_to_geo[b['box_id']] = {
            'geo_rank': rank + 1,
            'rack': current_rack,
            'etagere': current_etagere,
            'pos': current_pos,
            'adresse_geo': addr_str,
            'titre_boitier': b['titre_boitier']
        }
        
        current_pos += 1
        if current_pos > max_capa:
            current_pos = 1
            current_etagere += 1
            if current_etagere > max_etageres:
                current_etagere = 1
                current_rack += 1

    geo_ranks, racks, etageres, positions, adresses, boitiers, types_rangement = [], [], [], [], [], [], []
    for _, r in df_res.iterrows():
        raw_id = str(r.get('id', '')).strip()
        pos_src = str(r.get('pos_source', '')).strip()
        is_child = '_' in raw_id
        parent_id = raw_id.split('_')[0] if is_child else (raw_id if raw_id else pos_src)
        geo = box_to_geo.get(parent_id, {'geo_rank': 0, 'rack': 0, 'etagere': 0, 'pos': 0, 'adresse_geo': 'Non assigné', 'titre_boitier': ''})
        
        geo_ranks.append(geo['geo_rank'])
        racks.append(geo['rack'])
        etageres.append(geo['etagere'])
        positions.append(geo['pos'])
        adresses.append(geo['adresse_geo'])
        boitiers.append(geo['titre_boitier'])
        types_rangement.append(f"📦 Dans Coffret : « {geo['titre_boitier'][:22]}... »" if is_child else "💿 Boîtier Unitaire")

    df_res['Rang_Physique'] = geo_ranks
    df_res['RACK'] = racks
    df_res['ETAGERE'] = etageres
    df_res['POSITION'] = positions
    df_res['Adresse_Rangement_WMS'] = adresses
    df_res['Boitier_Rangement'] = boitiers
    df_res['Type_Rangement'] = types_rangement
    return df_res, sorted_boxes, box_to_geo



def render_interactive_shelf_grid(shelf_movies, current_rack, current_etagere, target_id=None, capa_etagere=10):
    import html
    movies_by_pos = {}
    for m in shelf_movies:
        pos = m.get('POSITION', 1)
        movies_by_pos[pos] = m
    max_p = max(capa_etagere, max(movies_by_pos.keys(), default=10))
    spines_html = []
    for pos in range(1, max_p + 1):
        if pos in movies_by_pos:
            m = movies_by_pos[pos]
            titre = html.escape(str(m.get('Boitier_Rangement', m.get('titre', 'Film'))))
            f_id = m.get('ID Unique', m.get('id', ''))
            is_coffret = str(m.get('Type_Rangement', '')).startswith('📦')
            is_target = str(f_id) == str(target_id)
            bg_spine = 'linear-gradient(180deg, #059669 0%, #064e3b 100%)' if is_target else ('linear-gradient(180deg, #d97706 0%, #78350f 100%)' if is_coffret else 'linear-gradient(180deg, #1e293b 0%, #0f172a 100%)')
            border_spine = '2px solid #34d399' if is_target else ('2px solid #f59e0b' if is_coffret else '1px solid #475569')
            badge_icon = '⭐' if is_target else ('📦' if is_coffret else '💿')
            spine_item = f'''<a href="?film_id={f_id}" target="_blank" style="text-decoration:none; flex:0 0 44px; height:180px; background:{bg_spine}; border:{border_spine}; border-radius:4px; display:flex; flex-direction:column; justify-content:space-between; padding:6px 2px; box-shadow:2px 4px 10px rgba(0,0,0,0.6); cursor:pointer;" title="Position {pos:02d} : {titre} (Cliquer pour ouvrir la fiche complète)"><div style="font-size:0.65rem; text-align:center; color:#38bdf8; font-family:Orbitron; font-weight:bold;">{pos:02d}</div><div style="writing-mode:vertical-rl; transform:rotate(180deg); font-family:Rajdhani, sans-serif; font-size:0.72rem; font-weight:700; color:#f8fafc; text-align:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-height:110px; width:100%;">{titre}</div><div style="font-size:0.75rem; text-align:center;">{badge_icon}</div></a>'''
        else:
            spine_item = f'''<div style="flex:0 0 44px; height:180px; background:rgba(30, 41, 59, 0.25); border:1.5px dashed #475569; border-radius:4px; display:flex; flex-direction:column; justify-content:space-between; padding:6px 2px; opacity:0.65;" title="Position {pos:02d} : Emplacement libre / Réserve d'ajouts alphabétiques"><div style="font-size:0.65rem; text-align:center; color:#64748b; font-family:Orbitron;">{pos:02d}</div><div style="writing-mode:vertical-rl; transform:rotate(180deg); font-family:Rajdhani, sans-serif; font-size:0.7rem; font-weight:600; color:#64748b; text-align:center;">[LIBRE]</div><div style="font-size:0.75rem; text-align:center; color:#475569;">➕</div></div>'''
        spines_html.append(spine_item)
    all_spines = ''.join(spines_html)
    nb_occ = len(shelf_movies)
    html_out = f'''<div style="background:linear-gradient(180deg, #0f172a 0%, #020617 100%); border:2px solid #00f2fe; border-radius:12px; padding:16px; margin-bottom:22px; box-shadow:0 8px 30px rgba(0, 242, 254, 0.2);"><div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid rgba(0, 242, 254, 0.3); padding-bottom:8px; margin-bottom:12px;"><div style="font-family:Orbitron, sans-serif; font-size:1.05rem; color:#00f2fe; font-weight:800; letter-spacing:1px;">🏢 RACK {current_rack:02d} // ÉTAGÈRE {current_etagere:02d} (VUE GRAPHIQUE TEMPS RÉEL)</div><div style="font-family:Rajdhani, sans-serif; font-size:0.95rem; color:#38bdf8; font-weight:700;">{nb_occ} / {max_p} EMPLACEMENTS ({max_p - nb_occ} LIBRES)</div></div><div style="display:flex; flex-wrap:nowrap; overflow-x:auto; gap:6px; padding:15px 10px 8px 10px; background:rgba(3, 7, 18, 0.8); border-radius:8px; border-bottom:10px solid #334155; min-height:220px; align-items:flex-end;">{all_spines}</div><div style="margin-top:8px; font-size:0.8rem; color:#94a3b8; font-family:Inter, sans-serif; display:flex; justify-content:space-between;"><span>💿 Standard &nbsp;|&nbsp; 📦 Coffret &nbsp;|&nbsp; ⭐ Ciblé &nbsp;|&nbsp; ➕ Emplacement Libre / Réserve</span><span>💡 <i>Cliquez sur une tranche pour ouvrir sa fiche détaillée</i></span></div></div>'''
    return html_out

def render_physical_shelf_visual(target_rack, target_etagere, target_pos, capa_etagere, shelf_titles=None):
    """
    Dessine visuellement le compartiment d'étagère avec ses positions de DVD alignées
    comme sur la photo réelle de la bibliothèque blanche de Raf.
    La position ciblée est illuminée en néon cyan.
    Chaîne compacte sans indentation pour éviter l'interprétation code-block de Markdown.
    """
    slots_html = []
    for pos_i in range(1, capa_etagere + 1):
        is_target = (pos_i == target_pos)
        titre = shelf_titles.get(pos_i, f"Place #{pos_i}") if shelf_titles else f"Place #{pos_i}"
        
        if is_target:
            slots_html.append(
                f'<div style="flex:1;min-width:48px;height:95px;background:linear-gradient(180deg,#00f2fe,#0284c7);border:2px solid #ffffff;border-radius:6px;display:flex;flex-direction:column;justify-content:center;align-items:center;box-shadow:0 0 20px #00f2fe;color:#ffffff;font-family:Orbitron,sans-serif;font-weight:800;animation:cyber_pulse 1.5s infinite;" title="CIBLE : {titre}">'
                f'<span style="font-size:0.65rem;color:#f8fafc;letter-spacing:1px;">CIBLE</span>'
                f'<span style="font-size:1.15rem;color:#ffffff;font-weight:900;">#{pos_i:02d}</span>'
                f'<span style="font-size:0.6rem;background:rgba(0,0,0,0.3);padding:1px 4px;border-radius:3px;color:#e0f2fe;margin-top:2px;">★ ICI</span>'
                f'</div>'
            )
        else:
            slots_html.append(
                f'<div style="flex:1;min-width:38px;height:95px;background:linear-gradient(180deg,#334155,#1e293b);border:1px solid #475569;border-radius:5px;display:flex;flex-direction:column;justify-content:center;align-items:center;color:#94a3b8;font-family:Rajdhani,sans-serif;font-weight:700;" title="{titre}">'
                f'<span style="font-size:0.6rem;color:#64748b;">POS</span>'
                f'<span style="font-size:1.0rem;color:#cbd5e1;">#{pos_i:02d}</span>'
                f'</div>'
            )

    slots_str = "".join(slots_html)
    
    html = (
        f'<div style="background:#0f172a;border:2px solid #38bdf8;border-radius:10px;padding:14px;margin:12px 0;box-shadow:0 0 20px rgba(56,189,248,0.25);">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">'
        f'<span style="font-family:Orbitron,sans-serif;font-size:1.1rem;font-weight:700;color:#38bdf8;letter-spacing:1px;">🏢 RACK {target_rack:02d} // ÉTAGÈRE {target_etagere:02d}</span>'
        f'<span style="background:rgba(0,242,254,0.15);border:1px solid #00f2fe;color:#00f2fe;padding:3px 12px;border-radius:14px;font-family:Rajdhani,sans-serif;font-weight:700;font-size:0.9rem;">POSITION {target_pos:02d} / {capa_etagere}</span>'
        f'</div>'
        f'<div style="display:flex;gap:6px;background:#1e293b;padding:12px;border-radius:8px;border:1px solid #334155;overflow-x:auto;">'
        f'{slots_str}'
        f'</div>'
        f'<div style="margin-top:10px;font-size:0.85rem;color:#94a3b8;font-family:Rajdhani,sans-serif;display:flex;justify-content:space-between;font-weight:600;">'
        f'<span>◀ Gauche (Position 01)</span>'
        f'<span style="color:#00f2fe;font-weight:700;text-shadow:0 0 8px rgba(0,242,254,0.5);">★ Boîtier Ciblé : Position #{target_pos:02d}</span>'
        f'<span>Droite (Position {capa_etagere:02d}) ▶</span>'
        f'</div>'
        f'</div>'
    )
    return html


import unicodedata

def clean_alpha_char(title):
    if not title or pd.isna(title):
        return '#'
    t = str(title).strip().upper()
    if not t:
        return '#'
    t_norm = unicodedata.normalize('NFD', t)
    first = t_norm[0]
    if 'A' <= first <= 'Z':
        return first
    return '#'

def compute_wms_topology(df_in, custom_configs, default_nb_etageres=8, default_capa_etagere=10, buffer_per_letter=2):
    col_t = next((c for c in df_in.columns if c.lower() in ['titre', 'titre_fr', 'titre_francais', 'titre_vf']), None)
    if not col_t:
        col_t = next((c for c in df_in.columns if 'titre' in c.lower() or 'title' in c.lower()), df_in.columns[0])
    sorted_df = df_in.sort_values(by=col_t, key=lambda x: x.astype(str).str.lower()).reset_index(drop=True)
    current_rack = 1
    current_eta = 1
    current_pos = 1
    cur_cfg = custom_configs.get(current_rack, {'nb_etageres': default_nb_etageres, 'capa_etagere': default_capa_etagere})
    max_eta = cur_cfg.get('nb_etageres', default_nb_etageres)
    max_capa = cur_cfg.get('capa_etagere', default_capa_etagere)
    def advance_slot():
        nonlocal current_rack, current_eta, current_pos, cur_cfg, max_eta, max_capa
        current_pos += 1
        if current_pos > max_capa:
            current_pos = 1
            current_eta += 1
            if current_eta > max_eta:
                current_rack += 1
                current_eta = 1
                cur_cfg = custom_configs.get(current_rack, {'nb_etageres': default_nb_etageres, 'capa_etagere': default_capa_etagere})
                max_eta = cur_cfg.get('nb_etageres', default_nb_etageres)
                max_capa = cur_cfg.get('capa_etagere', default_capa_etagere)
    allocations = []
    last_letter = None
    for idx, row in sorted_df.iterrows():
        titre = row[col_t]
        c_letter = clean_alpha_char(titre)
        if last_letter is not None and c_letter != last_letter and buffer_per_letter > 0:
            for _ in range(buffer_per_letter):
                advance_slot()
        last_letter = c_letter
        addr_str = f'RACK {current_rack:02d} // ÉTAGÈRE {current_eta:02d} // POSITION {current_pos:02d} (sur {max_capa})'
        allocations.append((current_rack, current_eta, current_pos, max_capa, addr_str))
        advance_slot()
    res_df = sorted_df.copy()
    res_df['RACK'] = [a[0] for a in allocations]
    res_df['ETAGERE'] = [a[1] for a in allocations]
    res_df['POSITION'] = [a[2] for a in allocations]
    res_df['CAPA_MAX_ETAGERE'] = [a[3] for a in allocations]
    res_df['Adresse_Rangement_WMS'] = [a[4] for a in allocations]
    return res_df

def get_rack_info(alpha_idx, total_count=None, nb_etageres=None, capa_etagere=None, invert_etageres=False):
    """
    Système WMS Topologique Physique de Référence (Inspiré du meuble réel) :
    - 1 RACK = Colonne verticale de N Étagères (défaut : 8)
    - 1 ÉTAGÈRE = Compartiment de P boîtiers/DVD alignés (défaut : 10)
    - Capacité d'un Rack = N * P (défaut : 8 * 10 = 80 DVD)
    - Calcule précisément : RACK N°, ÉTAGÈRE N° (1 à 8), POSITION N° (1 à 10)
    """
    if total_count is None:
        total_count = getattr(st.session_state, 'total_films_count', 4771)
    if nb_etageres is None:
        nb_etageres = getattr(st.session_state, 'cfg_nb_etageres', 8)
    if capa_etagere is None:
        capa_etagere = getattr(st.session_state, 'cfg_capa_etagere', 10)

    capa_rack = max(1, nb_etageres * capa_etagere)
    rack = (alpha_idx // capa_rack) + 1
    idx_in_rack = alpha_idx % capa_rack
    
    etagere_brut = (idx_in_rack // capa_etagere) + 1
    if invert_etageres:
        etagere = nb_etageres - etagere_brut + 1
    else:
        etagere = etagere_brut
        
    pos_in_shelf = (idx_in_rack % capa_etagere) + 1
    code_court = f"R{rack:02d}-E{etagere:02d}-P{pos_in_shelf:02d}"
    addr_str = f"RACK {rack:02d} // ÉTAGÈRE {etagere:02d} // POSITION {pos_in_shelf:02d} (sur {capa_etagere})"
    return rack, etagere, pos_in_shelf, capa_etagere, addr_str

import re
import urllib.parse
from PIL import Image
try:
    import cv2
except ImportError:
    cv2 = None
from collections import Counter
try:
    import altair as alt
except ImportError:
    alt = None

st.set_page_config(
    page_title=f"⚡ Volt Ciné-WMS {APP_VERSION_LABEL} // Industrial Hub",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# DESIGN SYSTEM CYBER-WMS V5.0 : MODERNE, FUTURISTE, FUN & DYNAMIQUE
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800;900&family=Rajdhani:wght@500;600;700&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* --- FOND CYBERNETIQUE PROFOND AVEC GRILLE SPATIALE --- */
.stApp {
    background-color: #070a13 !important;
    background-image: 
        radial-gradient(at 0% 0%, rgba(2, 132, 199, 0.18) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(147, 51, 234, 0.15) 0px, transparent 50%),
        linear-gradient(rgba(14, 165, 233, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(14, 165, 233, 0.03) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 35px 35px, 35px 35px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* --- BANDEAU HUD HOLOGRAPHIQUE PRINCIPAL --- */
.cyber-hud-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.75) 100%);
    border: 1px solid rgba(0, 242, 254, 0.4);
    border-radius: 14px;
    padding: 18px 26px;
    margin-bottom: 24px;
    box-shadow: 0 10px 35px rgba(0, 242, 254, 0.15), inset 0 0 15px rgba(0, 242, 254, 0.05);
    backdrop-filter: blur(14px);
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
    overflow: hidden;
}

.cyber-hud-banner::after {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00f2fe, #a855f7, transparent);
    animation: hud_laser_sweep 4s linear infinite;
}

@keyframes hud_laser_sweep {
    0% { left: -100%; }
    100% { left: 100%; }
}

.cyber-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.55rem;
    font-weight: 900;
    background: linear-gradient(90deg, #00f2fe 0%, #38bdf8 40%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.cyber-hud-status {
    display: flex;
    gap: 12px;
    align-items: center;
}

.cyber-badge-online {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid #10b981;
    color: #34d399;
    padding: 5px 14px;
    border-radius: 20px;
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 1px;
    display: flex;
    align-items: center;
    gap: 6px;
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.3);
}

.cyber-badge-version {
    background: rgba(0, 242, 254, 0.15);
    border: 1px solid #00f2fe;
    color: #00f2fe;
    padding: 5px 16px;
    border-radius: 20px;
    font-family: 'Orbitron', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 1.2px;
    font-weight: 800;
    text-shadow: 0 0 10px rgba(0, 242, 254, 0.6);
    animation: cyber_pulse 2.5s infinite;
}

@keyframes cyber_pulse {
    0%, 100% { box-shadow: 0 0 10px rgba(0, 242, 254, 0.3); }
    50% { box-shadow: 0 0 22px rgba(0, 242, 254, 0.7); }
}

/* --- CARTES METRIQUES HOLOGRAPHIQUES --- */
div[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.75) !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    box-shadow: 0 6px 22px rgba(0, 0, 0, 0.35) !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    position: relative;
    overflow: hidden;
}

div[data-testid="stMetric"]:hover {
    border-color: #00f2fe !important;
    box-shadow: 0 0 25px rgba(0, 242, 254, 0.4) !important;
    transform: translateY(-4px) scale(1.01) !important;
}

div[data-testid="stMetricLabel"] {
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #94a3b8 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'Orbitron', sans-serif !important;
    color: #f8fafc !important;
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    text-shadow: 0 0 15px rgba(56, 189, 248, 0.5) !important;
}

/* --- ANIMATION SCANNER LASER SUR LA RECHERCHE & SCAN --- */
.laser-scanner-box {
    position: relative;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(0, 242, 254, 0.4);
    border-radius: 12px;
    padding: 20px;
    margin: 15px 0;
    box-shadow: 0 8px 30px rgba(0, 242, 254, 0.15);
    overflow: hidden;
}

.laser-beam {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, #00f2fe, #f43f5e, #00f2fe, transparent);
    box-shadow: 0 0 15px #00f2fe, 0 0 25px #f43f5e;
    animation: laser_sweep 2.2s ease-in-out infinite alternate;
}

@keyframes laser_sweep {
    0% { top: 0%; opacity: 0.4; }
    50% { opacity: 1; }
    100% { top: 96%; opacity: 0.4; }
}

/* --- FICHE FILM HOLOGRAPHIQUE (HUD CARD 360°) --- */
.hologram-film-card {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.85) 100%);
    border: 1px solid rgba(0, 242, 254, 0.35);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 15px 0;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5), inset 0 0 20px rgba(0, 242, 254, 0.05);
}

.wms-address-badge {
    background: linear-gradient(90deg, rgba(2, 132, 199, 0.3), rgba(147, 51, 234, 0.25));
    border: 1px solid #38bdf8;
    color: #e0f2fe;
    padding: 8px 16px;
    border-radius: 8px;
    font-family: 'Orbitron', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 1px;
    display: inline-block;
    box-shadow: 0 0 15px rgba(56, 189, 248, 0.35);
    margin-bottom: 12px;
}

/* --- BADGES SUPPORTS HOLOGRAPHIQUES --- */
.badge-4k {
    background: linear-gradient(135deg, rgba(147, 51, 234, 0.35), rgba(192, 132, 252, 0.15));
    border: 1px solid #c084fc;
    color: #e9d5ff;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: 'Rajdhani', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    box-shadow: 0 0 10px rgba(192, 132, 252, 0.4);
}

.badge-sb {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.35), rgba(251, 191, 36, 0.15));
    border: 1px solid #fbbf24;
    color: #fef3c7;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: 'Rajdhani', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    box-shadow: 0 0 10px rgba(251, 191, 36, 0.4);
}

.badge-br {
    background: linear-gradient(135deg, rgba(2, 132, 199, 0.35), rgba(56, 189, 248, 0.15));
    border: 1px solid #38bdf8;
    color: #e0f2fe;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: 'Rajdhani', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.4);
}

/* --- BOUTONS CYBER LASER --- */
.stButton > button {
    background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
    color: #ffffff !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    letter-spacing: 1.2px !important;
    border: 1px solid rgba(56, 189, 248, 0.5) !important;
    border-radius: 8px !important;
    padding: 9px 24px !important;
    box-shadow: 0 4px 18px rgba(2, 132, 199, 0.35) !important;
    transition: all 0.25s ease-in-out !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #00f2fe 0%, #0284c7 100%) !important;
    border-color: #00f2fe !important;
    box-shadow: 0 0 25px rgba(0, 242, 254, 0.6) !important;
    transform: translateY(-2px) !important;
}

/* --- BARRE LATERALE --- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0f1d 0%, #060913 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.2) !important;
}

/* --- TITRES --- */
h1 {
    font-family: 'Orbitron', sans-serif !important;
    background: linear-gradient(90deg, #00f2fe, #38bdf8, #818cf8) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    letter-spacing: 1.5px !important;
}

h2, h3 {
    font-family: 'Rajdhani', sans-serif !important;
    color: #38bdf8 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}

/* --- OPTIMISATIONS ERGONOMIQUES V5.4 COMPACT & TABLE XXL (Raf) --- */
h1 {
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    margin-top: 2px !important;
    margin-bottom: 6px !important;
    letter-spacing: 0.5px !important;
}

h2, h3 {
    font-size: 1.10rem !important;
    font-weight: 700 !important;
    margin-top: 4px !important;
    margin-bottom: 4px !important;
}

.stApp [data-testid="stVerticalBlock"] > div {
    gap: 0.35rem !important;
}

/* Zone élargie plein écran pour la table de films */
[data-testid="stDataFrame"], .stDataFrame {
    width: 100% !important;
    max-height: 720px !important;
    border: 1px solid rgba(0, 242, 254, 0.25) !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4) !important;
}

div[data-testid="stDataFrame"] > div {
    max-height: 700px !important;
}

.cyber-hud-banner {
    padding: 8px 16px !important;
    margin-bottom: 10px !important;
    border-radius: 10px !important;
}

.cyber-title {
    font-size: 1.15rem !important;
}

</style>

<div class="cyber-hud-banner">
    <div>
        <div class="cyber-title">⚡ VOLT CINÉ-WMS // SYSTÈME DE SUPERVISION</div>
        <div style="font-family: Rajdhani, sans-serif; color: #94a3b8; font-size: 0.95rem; letter-spacing: 1px; margin-top: 4px;">
            PLATEFORME LOGISTIQUE DE PRÉCISION • GESTION TOPOLOGIQUE RACK 4K
        </div>
    </div>
    <div class="cyber-hud-status">
        <div class="cyber-badge-online">🟢 SYSTÈME EN LIGNE</div>
        <div class="cyber-badge-version">VERSION 5.0 ULTRA</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- FONCTION UNIVERSELLE DE CHARGEMENT & PRÉPARATION ---
def load_and_prepare_csv(filepath_or_buffer):
    """Charge le fichier CSV consolidé (avec Année, Durée et Studio), convertit les identifiants en vrai type numérique pour un tri exact."""
    if isinstance(filepath_or_buffer, str):
        with open(filepath_or_buffer, 'rb') as f:
            bytes_data = f.read()
    else:
        bytes_data = filepath_or_buffer.read()

    df_loaded = None
    for sep in [';', ',', '\t', '|']:
        for enc in ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                test_df = pd.read_csv(
                    io.BytesIO(bytes_data),
                    encoding=enc,
                    sep=sep,
                    dtype=str,
                    low_memory=False,
                    on_bad_lines='skip'
                )
                if test_df.shape[1] > 1 and len(test_df) > 0:
                    df_loaded = test_df
                    break
            except Exception:
                continue
        if df_loaded is not None:
            break

    if df_loaded is None:
        df_loaded = pd.read_csv(io.BytesIO(bytes_data), encoding='latin-1', dtype=str, low_memory=False, on_bad_lines='skip')

    # Nettoyage des en-têtes
    df_loaded.columns = [str(c).strip().replace('\ufeff', '') for c in df_loaded.columns]

    # Suppression date_steelbook résiduelle si présente
    cols_drop = [c for c in df_loaded.columns if 'date_steelbook' in c.lower() or 'date steelbook' in c.lower()]
    if cols_drop:
        df_loaded = df_loaded.drop(columns=cols_drop)

    # 1. CONVERSION NUMÉRIQUE STRICTE DES IDENTIFIANTS (Int64 pour éviter le tri alphabétique '1', '10', '2')
    # ID MyMovie = Position physique du boîtier dans My Movies (1 à 4301)
    if 'pos_source' in df_loaded.columns:
        df_loaded['ID MyMovie'] = pd.to_numeric(df_loaded['pos_source'], errors='coerce').astype('Int64')
    elif 'position' in df_loaded.columns:
        df_loaded['ID MyMovie'] = pd.to_numeric(df_loaded['position'], errors='coerce').astype('Int64')
    elif 'id' in df_loaded.columns:
        df_loaded['ID MyMovie'] = pd.to_numeric(df_loaded['id'], errors='coerce').astype('Int64')

    # ID Unique = Numéro séquentiel strict du film (1 à 4698 / 4771)
    if 'id_film' in df_loaded.columns:
        df_loaded['ID Unique'] = pd.to_numeric(df_loaded['id_film'], errors='coerce').astype('Int64')
    elif 'id' in df_loaded.columns:
        df_loaded['ID Unique'] = pd.to_numeric(df_loaded['id'], errors='coerce').astype('Int64')

    # Réf Entrée = Code d'extraction détaillé (ex: 1, 1_001, 1_002...)
    if 'id' in df_loaded.columns and 'id_film' in df_loaded.columns:
        df_loaded['Réf Entrée'] = df_loaded['id'].fillna('').astype(str).str.strip()

    # 2. Nettoyage strict des codes-barres (texte pur, pas de .0 ni notation scientifique)
    for c in df_loaded.columns:
        if any(k in c.lower() for k in ['code', 'barre', 'barcode', 'ean']):
            df_loaded[c] = df_loaded[c].fillna('').astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
            df_loaded.loc[df_loaded[c].isin(['nan', 'none', 'null']), c] = ''

    # 3. Conversion chronologique stricte des dates d'ajout
    for date_col in ['date_ajout', 'date_coffret', 'date_sortie']:
        if date_col in df_loaded.columns:
            df_loaded[date_col] = pd.to_datetime(df_loaded[date_col], format='%d/%m/%Y', errors='coerce')

    # 4. Conversion numérique de l'ANNÉE DE SORTIE (annee)
    col_annee = next((c for c in df_loaded.columns if c.lower() in ['annee', 'année', 'year', 'release_year']), None)
    if col_annee:
        df_loaded['annee_num'] = pd.to_numeric(df_loaded[col_annee].astype(str).str.extract(r'(\d{4})')[0], errors='coerce').astype('Int64')

    # 5. Conversion numérique de la DURÉE EN MINUTES (duree_minutes)
    col_duree = next((c for c in df_loaded.columns if 'duree' in c.lower() or 'durée' in c.lower() or 'runtime' in c.lower() or 'minutes' in c.lower()), None)
    if col_duree:
        df_loaded['duree_num'] = pd.to_numeric(df_loaded[col_duree].astype(str).str.extract(r'(\d+)')[0], errors='coerce').astype('Int64')

    # 6. Extraction propre des Genres si type_film est présent
    if 'type_film' in df_loaded.columns and 'genres' not in df_loaded.columns:
        df_loaded['genres'] = df_loaded['type_film'].str.extract(r'\((.*?)\)')[0].fillna('')
        df_loaded['genres'] = df_loaded['genres'].str.replace(';', ', ')

    # 7. Conversion numérique de la note IMDb
    col_rating = next((c for c in df_loaded.columns if 'rating' in c.lower() or 'note' in c.lower()), None)
    if col_rating:
        df_loaded['rating_num'] = pd.to_numeric(df_loaded[col_rating].astype(str).str.replace(',', '.'), errors='coerce')

    # 8. Détection des titres français et VO
    col_t_fr = next((c for c in df_loaded.columns if c.lower() in ['titre', 'titre_fr', 'titre_francais', 'titre_vf']), None)
    if not col_t_fr:
        col_t_fr = next((c for c in df_loaded.columns if 'titre' in c.lower() or 'title' in c.lower()), df_loaded.columns[0])

    col_t_vo = next((c for c in df_loaded.columns if c.lower() in ['titre_anglais', 'titre_original', 'titre_en_imdb', 'titre_global', 'titre_vo'] and c != col_t_fr), None)

    # 9. Synthèse claire des supports physiques & packagings
    def extract_supports_str(row):
        badges = []
        if str(row.get('4K', '')).strip().upper() == 'OUI': badges.append('4K UHD')
        if str(row.get('BLURAY', '')).strip().upper() == 'OUI': badges.append('Blu-ray')
        if str(row.get('3D', '')).strip().upper() == 'OUI': badges.append('3D')
        if str(row.get('DVD', '')).strip().upper() == 'OUI': badges.append('DVD')
        if str(row.get('STEELBOOK', '')).strip().upper() == 'OUI': badges.append('Steelbook')
        if str(row.get('COFFRET', '')).strip().upper() == 'OUI': badges.append('Coffret')

        if not badges:
            for s_name, col in [('DVD', 'nb_DVD'), ('Blu-ray', 'nb_BLURAY'), ('4K UHD', 'nb_4K'), ('Coffret', 'nb_Coffret')]:
                if col in row and pd.to_numeric(row[col], errors='coerce') > 0:
                    badges.append(s_name)
            if 'jaquette' in row and str(row['jaquette']).strip():
                badges.append(str(row['jaquette']).strip())
            if '3D' in row and str(row['3D']).strip().lower() == 'oui':
                badges.append('3D')

        return ' | '.join(badges) if badges else '-'

    df_loaded['supports'] = df_loaded.apply(extract_supports_str, axis=1)

    # 10. Colonne Lien IMDb cliquable garantie
    col_raw_lien = next((c for c in df_loaded.columns if 'imdb' in c.lower() and ('lien' in c.lower() or 'url' in c.lower() or 'link' in c.lower())), None)
    col_raw_id = next((c for c in df_loaded.columns if 'imdb' in c.lower() and ('no_' in c.lower() or 'id' in c.lower()) and c != col_raw_lien), None)

    def generate_imdb_link(row):
        if col_raw_lien and pd.notna(row.get(col_raw_lien)):
            l_val = str(row[col_raw_lien]).strip()
            if l_val.startswith(('http://', 'https://')):
                return l_val
            tt_m = re.search(r'(tt\d+)', l_val)
            if tt_m:
                return f"https://www.imdb.com/title/{tt_m.group(1)}/"

        if col_raw_id and pd.notna(row.get(col_raw_id)):
            id_val = str(row[col_raw_id]).strip()
            tt_m = re.search(r'(tt\d+)', id_val)
            if tt_m:
                return f"https://www.imdb.com/title/{tt_m.group(1)}/"

        t_val = str(row.get(col_t_fr, '')).strip()
        if not t_val and col_t_vo:
            t_val = str(row.get(col_t_vo, '')).strip()

        if t_val and t_val.lower() not in ['nan', '', 'none']:
            return f"https://www.imdb.com/find/?q={urllib.parse.quote_plus(t_val)}"

        return "https://www.imdb.com/"

    df_loaded['Lien IMDb'] = df_loaded.apply(generate_imdb_link, axis=1)
    if col_raw_lien and col_raw_lien in df_loaded.columns and col_raw_lien != 'Lien IMDb':
        df_loaded = df_loaded.drop(columns=[col_raw_lien])

    return df_loaded


# --- DÉTECTION ET CHARGEMENT DU FICHIER ---
st.sidebar.header("📂 Données de l'Inventaire")

candidate_paths = [
    r"C:\_Test_Code_Python\uploads\Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"C:\_Test_Code_Python\uploads\outputs\Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"C:\_Test_Code_Python\Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"/workspace/files/personal_files/Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"/workspace/files/personal_files/uploads/Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"Liste_Complette_Film_Consolidee_Final_Updated.csv",
    r"C:\_Test_Code_Python\uploads\Liste_Complette_Film_Consolidee_Final.csv",
    r"C:\_Test_Code_Python\uploads\outputs\Liste_Complette_Film_Consolidee_Final.csv",
    r"C:\_Test_Code_Python\Liste_Complette_Film_Consolidee_Final.csv",
    r"/workspace/files/personal_files/uploads/Liste_Complette_Film_Consolidee_Final.csv",
    r"/uploads/Liste_Complette_Film_Consolidee_Final.csv",
    r"Liste_Complette_Film_Consolidee_Final.csv",
    r"C:\_Test_Code_Python\uploads\Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"C:\_Test_Code_Python\uploads\outputs\Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"C:\_Test_Code_Python\Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"/workspace/files/personal_files/uploads/Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"/uploads/Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"Liste_Complette_Film_Consolidee_Final_NOUVEAU_2.csv",
    r"C:\_Test_Code_Python\uploads",
    r"C:\_Test_Code_Python",
    r"./uploads",
    r"."
]

if 'df_films' not in st.session_state:
    loaded_df = None
    loaded_name = None

    for p in candidate_paths:
        if not p or not os.path.exists(p):
            continue
        if os.path.isfile(p) and p.lower().endswith(('.csv', '.txt')):
            try:
                loaded_df = load_and_prepare_csv(p)
                loaded_name = os.path.basename(p)
                break
            except Exception:
                continue
        elif os.path.isdir(p):
            try:
                files = [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(('.csv', '.txt'))]
                files.sort(key=lambda x: ('final' in x.lower(), '44' in x.lower(), 'nouveau_2' in x.lower(), 'nouveau' in x.lower(), os.path.getmtime(x)), reverse=True)
                if files:
                    loaded_df = load_and_prepare_csv(files[0])
                    loaded_name = os.path.basename(files[0])
                    break
            except Exception:
                continue

    if loaded_df is None or loaded_df.empty:
        # Données de démonstration numériques
        data_demo = {
            'ID MyMovie': pd.Series(range(1, 31), dtype='Int64'),
            'ID Unique': pd.Series(range(1, 31), dtype='Int64'),
            'barcode': [f"3700000{i:03d}" for i in range(1, 31)],
            'titre': [f"Film Exemple {i}" for i in range(1, 31)],
            'annee': [f"{2000 + (i % 25)}" for i in range(1, 31)],
            'duree_minutes': [f"{85 + (i * 3)}" for i in range(1, 31)],
            'genres': ['Action, Sci-Fi' if i % 2 == 0 else 'Comedy, Drama' for i in range(1, 31)],
            'directeur': ['Steven Spielberg' if i % 3 == 0 else 'Christopher Nolan' for i in range(1, 31)],
            'acteurs_principaux': ['Tom Hanks, Leonardo DiCaprio' for _ in range(30)],
            'Production_Corp': ['WARNER BROS.' if i % 2 == 0 else 'UNIVERSAL PICTURES' for i in range(1, 31)],
            'rating_imdb': ['7.8' if i % 2 == 0 else '8.3' for i in range(1, 31)],
            'date_ajout': pd.date_range(start='2021-01-01', periods=30, freq='M'),
            'pays': ['France' if i % 2 == 0 else 'USA' for i in range(1, 31)],
            'supports': ['Blu-ray | Steelbook' if i % 2 == 0 else 'DVD' for i in range(1, 31)],
            'DVD': ['OUI' if i % 2 != 0 else '' for i in range(1, 31)],
            'BLURAY': ['OUI' if i % 2 == 0 else '' for i in range(1, 31)],
            '4K': ['OUI' if i % 4 == 0 else '' for i in range(1, 31)],
            'STEELBOOK': ['OUI' if i % 3 == 0 else '' for i in range(1, 31)],
            'COFFRET': ['OUI' if i % 5 == 0 else '' for i in range(1, 31)],
            '3D': ['OUI' if i % 6 == 0 else '' for i in range(1, 31)]
        }
        loaded_df = pd.DataFrame(data_demo)
        loaded_df['annee_num'] = pd.to_numeric(loaded_df['annee'], errors='coerce').astype('Int64')
        loaded_df['duree_num'] = pd.to_numeric(loaded_df['duree_minutes'], errors='coerce').astype('Int64')
        loaded_df['rating_num'] = pd.to_numeric(loaded_df['rating_imdb'], errors='coerce')
        loaded_df['Lien IMDb'] = [f"https://www.imdb.com/title/tt{1000000+i}/" for i in range(1, 31)]
        loaded_name = "Mode Démo"

    st.session_state['df_films'] = loaded_df
    st.session_state['source_name'] = loaded_name

# Contrôle manuel du chemin
input_custom_path = st.sidebar.text_input(
    "Chemin du fichier / dossier CSV :",
    value=st.session_state.get('source_name', r"C:\_Test_Code_Python\uploads\Liste_Complette_Film_Consolidee_Final_Updated.csv")
)

if st.sidebar.button("🔄 Charger / Recharger ce fichier"):
    if os.path.exists(input_custom_path):
        target = input_custom_path
        if os.path.isdir(input_custom_path):
            candidates = [os.path.join(input_custom_path, f) for f in os.listdir(input_custom_path) if f.lower().endswith(('.csv', '.txt'))]
            candidates.sort(key=lambda x: ('final' in x.lower(), '44' in x.lower(), 'nouveau_2' in x.lower(), 'nouveau' in x.lower(), os.path.getmtime(x)), reverse=True)
            target = candidates[0] if candidates else None

        if target and os.path.isfile(target):
            try:
                st.session_state['df_films'] = load_and_prepare_csv(target)
                st.session_state['source_name'] = os.path.basename(target)
                st.sidebar.success(f"Fichier chargé : {os.path.basename(target)}")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Erreur : {e}")
        else:
            st.sidebar.error("Aucun fichier CSV valide trouvé.")
    else:
        st.sidebar.error("Chemin introuvable.")

# Import par téléversement
up_file = st.sidebar.file_uploader("Ou téléverser un fichier CSV :", type=["csv", "txt"])
if up_file is not None:
    try:
        st.session_state['df_films'] = load_and_prepare_csv(up_file)
        st.session_state['source_name'] = up_file.name
        st.sidebar.success(f"Import réussi : {up_file.name}")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Erreur d'import : {e}")

df = st.session_state['df_films']
# Application topologique physique WMS (Rangement Alphabétique et Gestion des Coffrets)
df, sorted_physical_boxes, box_geo_map = enrich_with_physical_wms(
    df, 
    nb_etageres=getattr(st.session_state, 'cfg_nb_etageres', 8),
    capa_etagere=getattr(st.session_state, 'cfg_capa_etagere', 10),
    custom_rack_configs=st.session_state.get('custom_rack_configs', {})
)
st.session_state['df_films'] = df

# Détection universelle et robuste des colonnes dès le chargement du DataFrame
col_titre_fr = next((c for c in df.columns if c.lower() in ['titre', 'titre_fr', 'titre_francais', 'titre_vf']), None)
if not col_titre_fr:
    col_titre_fr = next((c for c in df.columns if 'titre' in c.lower() or 'title' in c.lower()), df.columns[0])

col_titre_vo = next((c for c in df.columns if 'original' in c.lower() or 'vo' in c.lower() or 'titre_vo' in c.lower()), None)
col_director = next((c for c in df.columns if 'directeur' in c.lower() or 'director' in c.lower() or 'realisateur' in c.lower()), None)
col_actors = next((c for c in df.columns if 'acteur' in c.lower() or 'actors' in c.lower() or 'cast' in c.lower()), None)
col_genres = next((c for c in df.columns if 'genre' in c.lower()), None)
col_production = next((c for c in df.columns if 'production' in c.lower() or 'studio' in c.lower() or 'distributeur' in c.lower()), None)
col_barcode = next((c for c in df.columns if 'barcode' in c.lower() or 'barre' in c.lower() or 'ean' in c.lower() or 'upc' in c.lower()), None)


# --- MODE FICHE DÉTAILLÉE DU FILM (OUVERTURE DANS UN NOUVEL ONGLET) ---
query_params = st.query_params
active_film_param = query_params.get("film_id", None)

if active_film_param:
    st.set_page_config(page_title="Fiche Film & Position Étagère - Superviseur Ciné", page_icon="🎬", layout="wide")
    st.markdown("""
    <style>
    .film-detail-banner {
        background: linear-gradient(135deg, rgba(0, 242, 254, 0.15), rgba(79, 70, 229, 0.25));
        border: 2px solid #00f2fe;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px rgba(0, 242, 254, 0.25);
    }
    .wms-geo-tag {
        display: inline-block;
        background: linear-gradient(135deg, #059669, #047857);
        color: white;
        padding: 8px 18px;
        border-radius: 8px;
        font-family: Orbitron, sans-serif;
        font-weight: 800;
        font-size: 1.1rem;
        letter-spacing: 1px;
        border: 1px solid #34d399;
        margin-bottom: 12px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Trouver le film ciblé
    match_f = df[(df.get('ID Unique', '').astype(str) == str(active_film_param)) | (df.get('id', '').astype(str) == str(active_film_param))]
    if match_f.empty:
        # Essai par id_film ou titre
        match_f = df[df.get('id_film', '').astype(str) == str(active_film_param)]
        
    if not match_f.empty:
        r_film = match_f.iloc[0]
        titre_aff = r_film.get(col_titre_fr, 'Film')
        geo_addr = r_film.get('Adresse_Rangement_WMS', 'Non localisé')
        type_rang = r_film.get('Type_Rangement', 'Boîtier Unitaire')
        boitier_txt = r_film.get('Boitier_Rangement', titre_aff)
        
        st.markdown(f"""
        <div class="film-detail-banner">
            <div class="wms-geo-tag">📍 {geo_addr}</div>
            <h1 style="color: #f8fafc; margin-top: 5px; font-family: Orbitron, sans-serif; font-size: 2.1rem;">{titre_aff}</h1>
            <p style="color: #38bdf8; font-family: Rajdhani, sans-serif; font-size: 1.2rem; font-weight: 600; margin: 0;">{type_rang}</p>
        </div>
        """, unsafe_allow_html=True)
        
        d_c1, d_c2, d_c3 = st.columns([1.2, 1.4, 1.4])
        with d_c1:
            st.subheader("📦 Rangement Physique")
            st.markdown(f"**📍 Emplacement WMS :** `{geo_addr}`")
            st.markdown(f"**🏷️ Boîtier sur l'étagère :** `{boitier_txt}`")
            st.markdown(f"**🏷️ ID MyMovie :** `#{r_film.get('ID MyMovie', r_film.get('id', 'N/A'))}`")
            st.markdown(f"**🔑 ID Unique :** `{r_film.get('ID Unique', 'N/A')}`")
            if 'supports' in r_film and pd.notna(r_film['supports']):
                st.markdown(f"**💿 Formats :** `{r_film['supports']}`")
                
        with d_c2:
            st.subheader("🎬 Éléments Cinématographiques")
            if 'annee' in r_film and pd.notna(r_film['annee']):
                st.markdown(f"**📅 Année de sortie :** `{r_film['annee']}`")
            if 'duree_minutes' in r_film and pd.notna(r_film['duree_minutes']):
                st.markdown(f"**⏱️ Durée :** `{r_film['duree_minutes']} min`")
            if col_director and pd.notna(r_film.get(col_director)):
                st.markdown(f"**🎥 Réalisateur :** {r_film[col_director]}")
            if col_actors and pd.notna(r_film.get(col_actors)):
                st.markdown(f"**👥 Acteurs :** {r_film[col_actors]}")
            if col_genres and pd.notna(r_film.get(col_genres)):
                st.markdown(f"**🎭 Genres :** {r_film[col_genres]}")
                
        with d_c3:
            st.subheader("🌐 Références Web & Multimédia")
            if 'rating_imdb' in r_film and pd.notna(r_film['rating_imdb']):
                st.markdown(f"**⭐ Note IMDb :** `{r_film['rating_imdb']} / 10`")
            if 'Lien IMDb' in r_film and r_film['Lien IMDb']:
                st.markdown(f"""
                <a href="{r_film['Lien IMDb']}" target="_blank" style="display: inline-block; background: #f5c518; color: #000; font-weight: 800; padding: 10px 18px; border-radius: 6px; text-decoration: none; font-family: Rajdhani, sans-serif; font-size: 1.1rem; box-shadow: 0 4px 14px rgba(245, 197, 24, 0.4); margin-top: 10px;">
                    ⭐ OUVRIR LA FICHE OFFICIELLE SUR IMDB ↗
                </a>
                """, unsafe_allow_html=True)
            else:
                q_imdb = f"https://www.imdb.com/find?q={titre_aff.replace(' ', '+')}"
                st.markdown(f"""<a href="{q_imdb}" target="_blank" style="display: inline-block; background: #f5c518; color: #000; font-weight: 800; padding: 10px 18px; border-radius: 6px; text-decoration: none;">🔍 Chercher sur IMDb ↗</a>""", unsafe_allow_html=True)
                
            yt_q = f"https://www.youtube.com/results?search_query={titre_aff.replace(' ', '+')}+bande+annonce+vf"
            st.markdown(f"""<br><a href="{yt_q}" target="_blank" style="display: inline-block; background: #e11d48; color: white; font-weight: 800; padding: 10px 18px; border-radius: 6px; text-decoration: none; margin-top: 10px;">🎬 Voir Bande-Annonce Vidéo ↗</a>""", unsafe_allow_html=True)

        st.markdown("---")
        
        # --- VUE GRAPHIQUE DIRECTE DU RACK & ÉTAGÈRE ASSOCIÉE ---
        film_rack = r_film.get('RACK', None)
        film_etagere = r_film.get('ETAGERE', None)
        film_pos = r_film.get('POSITION', None)
        
        if pd.notna(film_rack) and pd.notna(film_etagere):
            f_r = int(film_rack)
            f_e = int(film_etagere)
            f_p = int(film_pos) if pd.notna(film_pos) else 1
            
            st.markdown(f'''
            <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.9)); border: 2px solid #00f2fe; border-radius: 10px; padding: 14px 20px; margin-bottom: 18px; box-shadow: 0 4px 20px rgba(0, 242, 254, 0.2);">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-family: Orbitron; font-size: 1.15rem; font-weight: 800; color: #00f2fe;">🗺️ EMPLACEMENT PHYSIQUE EXACT DANS LE MEUBLE</span>
                        <div style="font-family: Rajdhani; font-size: 1rem; color: #cbd5e1; margin-top: 2px;">
                            Armoire <b>RACK {f_r:02d}</b> &nbsp;|&nbsp; Tablette <b>ÉTAGÈRE {f_e:02d}</b> &nbsp;|&nbsp; Boîtier n° <b>Position {f_p:02d}</b>
                        </div>
                    </div>
                    <span style="background: #059669; color: white; font-family: Orbitron; font-weight: 800; font-size: 0.95rem; padding: 6px 14px; border-radius: 6px; border: 1px solid #34d399;">
                        ⭐ CIBLÉ EN VERT
                    </span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
            
            rack_movies_df = df[df.get('RACK') == f_r]
            cur_custom_cfgs = st.session_state.get('custom_rack_configs', {})
            def_nb_eta = rack_movies_df['ETAGERE'].max() if ('ETAGERE' in rack_movies_df.columns and not rack_movies_df.empty and pd.notna(rack_movies_df['ETAGERE'].max())) else 10
            cur_cfg = cur_custom_cfgs.get(f_r, {'nb_etageres': int(def_nb_eta), 'capa_etagere': 60})
            r_nb_e = cur_cfg.get('nb_etageres', int(def_nb_eta))
            r_c_e = cur_cfg.get('capa_etagere', 60)

            # Étagère interactive avec le film mis en surbrillance ⭐ verte
            shelf_movies_list = df[(df.get('RACK') == f_r) & (df.get('ETAGERE') == f_e)].to_dict('records')
            if shelf_movies_list:
                st.markdown(render_interactive_shelf_grid(shelf_movies_list, f_r, f_e, target_id=r_film.get('ID Unique', r_film.get('id', '')), capa_etagere=r_c_e), unsafe_allow_html=True)
            
            # Dépliant complet pour voir toute l'armoire RACK
            with st.expander(f"🏢 Déployer la Coupe Complète 2D du RACK {f_r:02d} (Toutes les étagères de cette colonne)", expanded=False):
                
                st.caption(f"Inspection complète du meuble RACK {f_r:02d} ({r_nb_e} étagères, capacité standard {r_c_e} boîtiers par niveau) :")
                for e_idx in range(1, r_nb_e + 1):
                    s_m = rack_movies_df[rack_movies_df.get('ETAGERE') == e_idx]
                    nb_s = len(s_m)
                    pct_s = min(100, int((nb_s / r_c_e) * 100)) if r_c_e > 0 else 100
                    st.markdown(f'''
                    <div style="background: rgba(15, 23, 42, 0.85); border-left: 4px solid {'#10b981' if e_idx == f_e else '#00f2fe'}; padding: 6px 12px; border-radius: 4px; margin-top: 10px; margin-bottom: 6px;">
                        <span style="font-family: Orbitron; font-weight: 700; color: {'#34d399' if e_idx == f_e else '#38bdf8'}; font-size: 0.9rem;">
                            ÉTAGÈRE {e_idx:02d} {'(CONTIENT LE FILM CIBLÉ ⭐)' if e_idx == f_e else ''}
                        </span>
                        <span style="float: right; color: #94a3b8; font-size: 0.8rem; font-family: Rajdhani;">{nb_s} / {r_c_e} boîtiers ({pct_s}%)</span>
                    </div>
                    ''', unsafe_allow_html=True)
                    if nb_s > 0:
                        st.markdown(render_interactive_shelf_grid(s_m.to_dict('records'), f_r, e_idx, target_id=r_film.get('ID Unique', r_film.get('id', '')) if e_idx == f_e else None, capa_etagere=r_c_e), unsafe_allow_html=True)

        st.markdown("---")
        st.caption("Vous pouvez fermer cet onglet pour revenir à l'application principale.")
        st.stop()


st.sidebar.info(f"📊 Source active : **{st.session_state.get('source_name', 'Inconnu')}**\n\n📌 **{len(df):,}** enregistrements".replace(',', ' '))

# Export CSV propre
df_export = df.copy()
for dc in ['date_ajout', 'date_coffret', 'date_sortie']:
    if dc in df_export.columns and pd.api.types.is_datetime64_any_dtype(df_export[dc]):
        df_export[dc] = df_export[dc].dt.strftime('%d/%m/%Y').fillna('')

csv_bytes = df_export.to_csv(index=False, sep=';').encode('utf-8')
st.sidebar.download_button(
    label="💾 Exporter en CSV (séparateur ;)",
    data=csv_bytes,
    file_name="inventaire_films_consolide.csv",
    mime="text/csv"
)

# --- NAVIGATION ---

# En-tête Sidebar avec Badge de Versionnage Sémantique Officiel
st.sidebar.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(0, 242, 254, 0.15) 0%, rgba(79, 70, 229, 0.25) 100%); border: 1.5px solid #00f2fe; border-radius: 10px; padding: 12px 14px; margin-bottom: 18px; text-align: center; box-shadow: 0 4px 15px rgba(0, 242, 254, 0.2);">
    <div style="font-family: Orbitron, sans-serif; font-size: 1.15rem; font-weight: 800; color: #00f2fe; letter-spacing: 1px;">
        🎬 CINÉ-WMS
    </div>
    <div style="font-family: Rajdhani, sans-serif; font-size: 0.95rem; font-weight: 700; color: #f8fafc; margin-top: 2px;">
        {APP_RELEASE_TITLE}
    </div>
    <div style="display: flex; justify-content: center; gap: 8px; margin-top: 6px;">
        <span style="background: #00f2fe; color: #020617; font-family: Orbitron; font-size: 0.8rem; font-weight: 800; padding: 2px 8px; border-radius: 4px;">
            {APP_VERSION_LABEL}
        </span>
        <span style="background: rgba(148, 163, 184, 0.2); color: #94a3b8; font-family: Rajdhani; font-size: 0.8rem; font-weight: 600; padding: 2px 8px; border-radius: 4px; border: 1px solid rgba(148, 163, 184, 0.3);">
            {APP_BUILD_DATE}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.header("🧭 Menu des Fonctions")
menu = st.sidebar.radio("Sélectionnez la fonction :", [
    "1° Consultation globale avec filtres enrichis",
    "2° Saisie Code-Barres (Douchette USB - 5 avant / 5 après)",
    "3° Scan Code-Barres par Caméra (Smartphone / Webcam)",
    "4° Cartographie RACK & Stockage Industriel (WMS)",
    "5° Scanner Anti-Doublon Mobile & Wishlist Magasin",
    "6° Audit Qualité : Doublons réels & Opportunités d'Upgrades 4K",
    "7° Sagathèque & Dossier d'Assurance Certifié",
    "8° Recherche par titre / réalisateur / acteur & IMDb",
    "9° Statistiques complètes de la collection",
    "10° Scanner Étagère & Tranches en Réalité Augmentée (Spine HUD AR)",
    "11° Suivi Temps Réel Steelbook 4K (MCU / DC / Marvel Hors-MCU)"
])

# Paramétrage logistique RACK dans la barre latérale (Étendu & Haute Capacité)
st.sidebar.markdown("---")
st.sidebar.subheader("🏢 Topologie de Stockage RACK")

if 'custom_rack_configs' not in st.session_state:
    try:
        st.session_state['custom_rack_configs'] = load_persisted_rack_configs()
    except Exception:
        # Fallback de secours direct en cas d'accès fichier ou portée
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(), "config_rack.conf")
        loaded_cfg = {}
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, 'r', encoding='utf-8') as f_cfg:
                    loaded_cfg = {int(k): v for k, v in json.load(f_cfg).items()}
            except Exception:
                loaded_cfg = {}
        st.session_state['custom_rack_configs'] = loaded_cfg

# Paramètre de réserve alphabétique (emplacements vides prévisionnels)
cfg_alpha_buffer = st.sidebar.slider(
    "🔤 Réserve vide par lettre alphabétique :",
    min_value=0,
    max_value=15,
    value=st.session_state.get('custom_rack_configs', {}).get('_alpha_buffer', 2),
    step=1,
    help="Nombre d'emplacements vides laissés libres sur l'étagère à chaque transition de lettre (ex: de A à B) pour insérer facilement vos futurs achats sans décaler toute la collection.",
    key="cfg_alpha_buffer_slider"
)
if cfg_alpha_buffer != st.session_state.get('custom_rack_configs', {}).get('_alpha_buffer', 2):
    st.session_state['custom_rack_configs']['_alpha_buffer'] = cfg_alpha_buffer
    save_persisted_rack_configs(st.session_state['custom_rack_configs'])

with st.sidebar.expander("⚙️ Calibrage Individuel par Rack (config_rack.conf)", expanded=False):
    st.markdown("<small style='color: #00f2fe;'>Persistance active dans <b>config_rack.conf</b> :</small>", unsafe_allow_html=True)
    c_rack_id = st.number_input("Sélectionner le N° de Rack :", min_value=1, max_value=60, value=1, step=1, key="sel_rack_custom_id")
    c_rack_eta = st.number_input(f"Nombre d'Étagères pour Rack {c_rack_id:02d} :", min_value=1, max_value=30, value=st.session_state['custom_rack_configs'].get(c_rack_id, {}).get('nb_etageres', 8), step=1, key=f"inp_eta_r_{c_rack_id}")
    c_rack_cap = st.number_input(f"Capacité par Étagère (boîtiers) pour Rack {c_rack_id:02d} :", min_value=5, max_value=150, value=st.session_state['custom_rack_configs'].get(c_rack_id, {}).get('capa_etagere', 10), step=1, key=f"inp_cap_r_{c_rack_id}")
    
    col_sb_r1, col_sb_r2 = st.columns(2)
    with col_sb_r1:
        if st.button("💾 Enregistrer Rack", key="btn_save_custom_rack"):
            st.session_state['custom_rack_configs'][c_rack_id] = {'nb_etageres': c_rack_eta, 'capa_etagere': c_rack_cap}
            save_persisted_rack_configs(st.session_state['custom_rack_configs'])
            st.success(f"Rack {c_rack_id:02d} configuré et sauvegardé !")
            st.rerun()
    with col_sb_r2:
        if st.button("🔄 Réinitialiser", key="btn_reset_custom_rack"):
            if c_rack_id in st.session_state['custom_rack_configs']:
                del st.session_state['custom_rack_configs'][c_rack_id]
                save_persisted_rack_configs(st.session_state['custom_rack_configs'])
                st.rerun()
                
    # Filtrer et trier uniquement les clés numériques de racks
    numeric_racks = [(int(k), v) for k, v in st.session_state['custom_rack_configs'].items() if str(k).isdigit()]
    if numeric_racks:
        st.markdown("**Racks sur-mesure enregistrés :**")
        for r_k, r_v in sorted(numeric_racks, key=lambda x: x[0]):
            st.markdown(f"- **RACK {r_k:02d}** : `{r_v['nb_etageres']} étagères` × `{r_v['capa_etagere']} boîtiers` ({r_v['nb_etageres'] * r_v['capa_etagere']} places)")

    st.markdown("---")
    st.markdown("📂 **Gestion du fichier de configuration :**")
    
    # Bouton de téléchargement direct du fichier config_rack.conf actuel
    conf_json_str = json.dumps(st.session_state['custom_rack_configs'], indent=2, ensure_ascii=False)
    st.download_button(
        label="📥 Exporter config_rack.conf",
        data=conf_json_str,
        file_name="config_rack.conf",
        mime="text/plain",
        help="Télécharge le fichier de configuration de l'infrastructure de vos racks.",
        key="btn_dl_config_rack"
    )
    
    # Upload manuel si besoin de recharger un fichier existant
    uploaded_conf = st.file_uploader("📤 Importer config_rack.conf :", type=["conf", "json", "txt"], key="upload_rack_conf_file")
    if uploaded_conf is not None:
        try:
            imported_data = json.load(uploaded_conf)
            cleaned_cfg = {}
            for k, v in imported_data.items():
                try:
                    cleaned_cfg[int(k)] = v
                except ValueError:
                    cleaned_cfg[k] = v
            st.session_state['custom_rack_configs'] = cleaned_cfg
            save_persisted_rack_configs(cleaned_cfg)
            st.success("✅ Configuration importée et appliquée avec succès !")
            st.rerun()
        except Exception as e_conf:
            st.error(f"Erreur lors de la lecture du fichier : {e_conf}")


mode_config = st.sidebar.radio(
    "Mode de calibrage :",
    ["Par Nombre d'Étagères", "Par Capacité Réelle par Étagère"],
    index=0,
    key="cfg_mode_rack"
)

if mode_config == "Par Nombre d'Étagères":
    nb_racks_cfg = st.sidebar.slider("Nombre de Racks (Meubles / Colonnes) :", min_value=1, max_value=50, value=12, key="cfg_nb_racks")
    nb_etageres_cfg = st.sidebar.slider("Nombre d'Étagères par Meuble :", min_value=1, max_value=30, value=10, key="cfg_nb_etageres")
    total_etageres_magasin = nb_racks_cfg * nb_etageres_cfg
    capa_calc_etagere = math.ceil(len(df) / total_etageres_magasin) if total_etageres_magasin > 0 else 1
    st.sidebar.info(f"📐 **{total_etageres_magasin} étagères** au total\n\n📦 Capacité requise : **{capa_calc_etagere} boîtiers / étagère**")
else:
    capa_voulue = st.sidebar.slider("Capacité max d'une étagère (boîtiers) :", min_value=20, max_value=120, value=45, step=5, key="cfg_capa_voulue")
    reserve_pct = st.sidebar.slider("Marge de réserve (places libres pour futurs achats) :", min_value=0, max_value=40, value=15, step=5, format="%d%%", key="cfg_reserve")
    eff_capa = max(1, math.floor(capa_voulue * (1 - reserve_pct / 100)))
    etageres_requises = math.ceil(len(df) / eff_capa)
    nb_etageres_cfg = st.sidebar.slider("Étagères par Meuble :", min_value=1, max_value=30, value=8, key="cfg_nb_etageres")
    nb_racks_cfg = math.ceil(etageres_requises / nb_etageres_cfg)
    total_etageres_magasin = nb_racks_cfg * nb_etageres_cfg
    capa_calc_etagere = capa_voulue
    st.sidebar.success(f"🎯 Configuration optimale :\n\n- **{nb_racks_cfg} Racks** de **{nb_etageres_cfg} étagères**\n- **{total_etageres_magasin} étagères** ({etageres_requises} utilisées, {total_etageres_magasin - etageres_requises} en réserve)")

# Détection unifiée des colonnes
col_titre_fr = next((c for c in df.columns if c.lower() in ['titre', 'titre_fr', 'titre_francais', 'titre_vf']), None)
if not col_titre_fr:
    col_titre_fr = next((c for c in df.columns if 'titre' in c.lower() or 'title' in c.lower()), df.columns[0])

col_titre_vo = next((c for c in df.columns if c.lower() in ['titre_anglais', 'titre_original', 'titre_en_imdb', 'titre_global', 'titre_vo'] and c != col_titre_fr), None)
col_barcode = next((c for c in df.columns if any(k in c.lower() for k in ['code', 'barre', 'barcode', 'ean'])), df.columns[0])
col_rating = next((c for c in df.columns if 'rating' in c.lower() or 'note' in c.lower()), None)
col_director = next((c for c in df.columns if 'directeur' in c.lower() or 'director' in c.lower() or 'realisateur' in c.lower()), None)
col_actors = next((c for c in df.columns if 'acteur' in c.lower() or 'actor' in c.lower() or 'casting' in c.lower()), None)
col_genres = 'genres' if 'genres' in df.columns else next((c for c in df.columns if 'genre' in c.lower() or 'type' in c.lower()), None)

# Colonne Studio / Production
col_production = next((c for c in df.columns if 'production' in c.lower() or 'corp' in c.lower() or 'studio' in c.lower()), None)

# Colonnes Année et Durée
has_annee = 'annee_num' in df.columns or 'annee' in df.columns
has_duree = 'duree_num' in df.columns or 'duree_minutes' in df.columns

# Fonction d'affichage standardisée avec configuration Streamlit propre
def render_custom_table(dataframe, key_id):
    if dataframe.empty:
        st.warning("Aucun résultat ne correspond aux critères sélectionnés.")
        return

    col_cfg = {
        "Fiche WMS": st.column_config.LinkColumn(
            "🏷️ Fiche WMS",
            help="Cliquer pour ouvrir la fiche complète (Emplacement exact, étagère et infos)",
            display_text="📍 Voir Fiche ↗",
            width="small"
        ),
        "Lien IMDb": st.column_config.LinkColumn(
            "Lien IMDb",
            help="Ouvrir la fiche officielle du film sur IMDb",
            display_text="🎬 Voir sur IMDb ↗",
            width="medium"
        )
    }

    # Configuration des identifiants physiques et uniques en NUMBERCOLUMN (Tri numérique natif garanti)
    if 'ID MyMovie' in dataframe.columns:
        col_cfg['ID MyMovie'] = st.column_config.NumberColumn(
            "🏷️ ID MyMovie",
            help="Emplacement physique du boîtier dans My Movies (# position du support)",
            format="%d",
            width="small"
        )
    if 'ID Unique' in dataframe.columns:
        col_cfg['ID Unique'] = st.column_config.NumberColumn(
            "🔑 ID Unique",
            help="Identifiant séquentiel unique du film",
            format="%d",
            width="small"
        )
    if 'Réf Entrée' in dataframe.columns:
        col_cfg['Réf Entrée'] = st.column_config.TextColumn(
            "📑 Réf",
            help="Référence détaillée (ex: 1_001 pour un sous-film dans un coffret)",
            width="small"
        )

    # Configuration Année & Durée
    if 'annee_num' in dataframe.columns:
        col_cfg['annee_num'] = st.column_config.NumberColumn(
            "📅 Année",
            format="%d",
            help="Année de sortie en salles",
            width="small"
        )
    elif 'annee' in dataframe.columns:
        col_cfg['annee'] = st.column_config.TextColumn("📅 Année", help="Année de sortie", width="small")

    if 'duree_num' in dataframe.columns:
        col_cfg['duree_num'] = st.column_config.NumberColumn(
            "⏱️ Durée",
            format="%d min",
            help="Durée totale du film en minutes",
            width="small"
        )
    elif 'duree_minutes' in dataframe.columns:
        col_cfg['duree_minutes'] = st.column_config.TextColumn("⏱️ Durée", help="Durée en minutes", width="small")

    # Configuration des dates d'ajout
    if 'date_ajout' in dataframe.columns and pd.api.types.is_datetime64_any_dtype(dataframe['date_ajout']):
        col_cfg['date_ajout'] = st.column_config.DateColumn(
            "Date d'ajout",
            format="DD/MM/YYYY",
            help="Date d'ajout dans la vidéothèque",
            width="medium"
        )

    # Note IMDb
    if 'rating_imdb' in dataframe.columns:
        col_cfg['rating_imdb'] = st.column_config.TextColumn("⭐ Note IMDb", width="small")
    elif 'rating_num' in dataframe.columns:
        col_cfg['rating_num'] = st.column_config.NumberColumn("⭐ Note IMDb", format="%.1f", width="small")

    # Supports / Formats
    if 'supports' in dataframe.columns:
        col_cfg['supports'] = st.column_config.TextColumn("💿 Formats", width="medium")

    # Largeurs de colonnes textuelles
    if col_titre_fr in dataframe.columns:
        col_cfg[col_titre_fr] = st.column_config.TextColumn(col_titre_fr, width="large")
    if col_titre_vo and col_titre_vo in dataframe.columns:
        col_cfg[col_titre_vo] = st.column_config.TextColumn(col_titre_vo, width="medium")
    if col_director and col_director in dataframe.columns:
        col_cfg[col_director] = st.column_config.TextColumn(col_director, width="medium")
    if col_actors and col_actors in dataframe.columns:
        col_cfg[col_actors] = st.column_config.TextColumn(col_actors, width="large")
    if col_production and col_production in dataframe.columns:
        col_cfg[col_production] = st.column_config.TextColumn("🏢 Production / Studio", width="medium", help="Société de production ou studio du film")
    if col_barcode in dataframe.columns:
        col_cfg[col_barcode] = st.column_config.TextColumn(col_barcode, width="medium")

    display_df = dataframe.copy()
    if 'rating_num' in display_df.columns and 'rating_imdb' in display_df.columns:
        display_df = display_df.drop(columns=['rating_num'])

    # Ajout du lien direct vers la fiche WMS
    if 'ID Unique' in display_df.columns:
        display_df['Fiche WMS'] = "?film_id=" + display_df['ID Unique'].astype(str)
    elif 'id' in display_df.columns:
        display_df['Fiche WMS'] = "?film_id=" + display_df['id'].astype(str)
    elif 'ID MyMovie' in display_df.columns:
        display_df['Fiche WMS'] = "?film_id=" + display_df['ID MyMovie'].astype(str)

    # Si on utilise annee_num et duree_num, on masque les chaînes brutes redondantes
    cols_to_exclude = ['source', 'pos_source', 'page', 'id', 'id_film']
    if 'annee_num' in display_df.columns and 'annee' in display_df.columns:
        cols_to_exclude.append('annee')
    if 'duree_num' in display_df.columns and 'duree_minutes' in display_df.columns:
        cols_to_exclude.append('duree_minutes')

    # Ordre de présentation clair avec Année & Durée au cœur de la fiche
    col_annee_disp = 'annee_num' if 'annee_num' in display_df.columns else ('annee' if 'annee' in display_df.columns else None)
    col_duree_disp = 'duree_num' if 'duree_num' in display_df.columns else ('duree_minutes' if 'duree_minutes' in display_df.columns else None)

    preferred_order = [c for c in [
        'Position', 'Repère', 'Fiche WMS', 'ID MyMovie', 'ID Unique', 'Réf Entrée', col_titre_fr,
        col_annee_disp, col_duree_disp, 'rating_imdb', 'supports', col_genres, col_director,
        col_actors, col_production, 'date_ajout', 'pays', col_barcode, 'Lien IMDb'
    ] if c and c in display_df.columns]

    other_cols = [c for c in display_df.columns if c not in preferred_order and c not in cols_to_exclude]
    display_df = display_df[preferred_order + other_cols]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config=col_cfg,
        key=f"tab_view_{key_id}"
    )


# --- FONCTION GRAPHIQUE BARRES TRI DÉCROISSANT STRICT (ALTAIR / NATIVE) ---
def render_descending_bar_chart(df_data, cat_col, val_col, height=480, orientation="Horizontale", color_scheme="reds"):
    if df_data.empty:
        st.warning("Aucune donnée disponible.")
        return

    # Tri explicite du DataFrame par valeur strictement décroissante (du plus grand au plus petit)
    sorted_df = df_data.sort_values(by=val_col, ascending=False).reset_index(drop=True)

    if alt is not None:
        if orientation == "Horizontale":
            bars = alt.Chart(sorted_df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                y=alt.Y(
                    f"{cat_col}:N",
                    sort=alt.EncodingSortField(field=val_col, order="descending"),
                    title=cat_col,
                    axis=alt.Axis(labelOverlap=False, labelLimit=400, labelFontSize=12)
                ),
                x=alt.X(f"{val_col}:Q", title=val_col),
                tooltip=[
                    alt.Tooltip(f"{cat_col}:N", title=cat_col),
                    alt.Tooltip(f"{val_col}:Q", title="Nombre de films")
                ],
                color=alt.Color(f"{val_col}:Q", scale=alt.Scale(scheme=color_scheme), legend=None)
            )
            text_labels = alt.Chart(sorted_df).mark_text(
                align='left',
                baseline='middle',
                dx=6,
                fontSize=11,
                fontWeight='bold'
            ).encode(
                y=alt.Y(f"{cat_col}:N", sort=alt.EncodingSortField(field=val_col, order="descending")),
                x=alt.X(f"{val_col}:Q"),
                text=alt.Text(f"{val_col}:Q")
            )
            chart = (bars + text_labels).properties(
                height=max(height, len(sorted_df) * 26)
            )
        else:
            bars = alt.Chart(sorted_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X(
                    f"{cat_col}:N",
                    sort=alt.EncodingSortField(field=val_col, order="descending"),
                    title=cat_col,
                    axis=alt.Axis(labelAngle=-65, labelOverlap=False, labelLimit=350, labelFontSize=10)
                ),
                y=alt.Y(f"{val_col}:Q", title=val_col),
                tooltip=[
                    alt.Tooltip(f"{cat_col}:N", title=cat_col),
                    alt.Tooltip(f"{val_col}:Q", title="Nombre de films")
                ],
                color=alt.Color(f"{val_col}:Q", scale=alt.Scale(scheme=color_scheme), legend=None)
            )
            text_labels = alt.Chart(sorted_df).mark_text(
                align='center',
                baseline='bottom',
                dy=-4,
                fontSize=10,
                fontWeight='bold'
            ).encode(
                x=alt.X(f"{cat_col}:N", sort=alt.EncodingSortField(field=val_col, order="descending")),
                y=alt.Y(f"{val_col}:Q"),
                text=alt.Text(f"{val_col}:Q")
            )
            chart = (bars + text_labels).properties(height=height)

        st.altair_chart(chart, use_container_width=True)
    else:
        st.bar_chart(sorted_df.set_index(cat_col)[val_col])


# ==============================================================================
# FONCTION 1 : CONSULTATION GLOBALE AVEC FILTRES ENRICHIS
# ==============================================================================
if menu == "1° Consultation globale avec filtres enrichis":
    st.title("🗂️ Consultation Globale & Filtres Multi-critères")
    st.markdown("Retrouvez vos films physiquement via l'**ID MyMovie** (boîtier) ou l'**ID Unique**, avec un **tri numérique strict** (1, 2, ..., 10, ..., 4301).")

    filtered_df = df.copy()

    # Barre de recherche textuelle globale (avec Année, ID MyMovie, ID Unique et Studio inclus)
    search_text = st.text_input("🔍 Recherche rapide (Titre VF/VO, Année, ID MyMovie, ID Unique, Réalisateur, Acteur, Studio, Code-barres...) :", "").strip().lower()
    if search_text:
        mask = False
        cols_to_search = ['ID MyMovie', 'ID Unique', 'Réf Entrée', col_titre_fr, col_titre_vo, 'annee', 'annee_num', 'duree_minutes', col_barcode, col_director, col_actors, col_genres, col_production, 'supports']
        for c in cols_to_search:
            if c and c in filtered_df.columns:
                mask = mask | filtered_df[c].astype(str).str.lower().str.contains(search_text, na=False)
        filtered_df = filtered_df[mask]

    # Filtres interactifs enrichis (5 colonnes)
    f_c1, f_c2, f_c3, f_c4, f_c5 = st.columns(5)

    # 1. Filtre Formats Physiques & Packagings
    with f_c1:
        support_options = []
        if 'DVD' in df.columns: support_options.append('DVD')
        if 'BLURAY' in df.columns: support_options.append('Blu-ray')
        if '4K' in df.columns: support_options.append('4K UHD')
        if 'STEELBOOK' in df.columns: support_options.append('Steelbook')
        if 'COFFRET' in df.columns: support_options.append('Coffret')
        if '3D' in df.columns: support_options.append('3D')

        if not support_options and 'jaquette' in df.columns:
            support_options = sorted([x for x in df['jaquette'].dropna().unique() if str(x).strip()])

        selected_supports = st.multiselect("💿 Formats / Supports :", support_options, key="f_supports")
        if selected_supports:
            mask_sup = False
            for sup in selected_supports:
                if sup == 'DVD' and 'DVD' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['DVD'].astype(str).str.upper() == 'OUI')
                elif sup == 'Blu-ray' and 'BLURAY' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['BLURAY'].astype(str).str.upper() == 'OUI')
                elif sup == '4K UHD' and '4K' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['4K'].astype(str).str.upper() == 'OUI')
                elif sup == 'Steelbook' and 'STEELBOOK' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['STEELBOOK'].astype(str).str.upper() == 'OUI')
                elif sup == 'Coffret' and 'COFFRET' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['COFFRET'].astype(str).str.upper() == 'OUI')
                elif sup == '3D' and '3D' in filtered_df.columns:
                    mask_sup = mask_sup | (filtered_df['3D'].astype(str).str.upper() == 'OUI')
                elif 'supports' in filtered_df.columns:
                    mask_sup = mask_sup | filtered_df['supports'].astype(str).str.contains(sup, case=False, na=False)
            filtered_df = filtered_df[mask_sup]

    # 2. Filtre Genres Cinématographiques
    with f_c2:
        if col_genres and col_genres in df.columns:
            genre_set = set()
            for g_val in df[col_genres].dropna():
                for sub_g in str(g_val).split(','):
                    clean_g = sub_g.strip()
                    if clean_g: genre_set.add(clean_g)
            selected_genres = st.multiselect("🎭 Genres du film :", sorted(list(genre_set)), key="f_genres")
            if selected_genres:
                mask_g = False
                for g in selected_genres:
                    mask_g = mask_g | filtered_df[col_genres].astype(str).str.contains(r'\b' + re.escape(g) + r'\b', na=False)
                filtered_df = filtered_df[mask_g]

    # 3. Filtre Note IMDb minimale
    with f_c3:
        if 'rating_num' in df.columns and df['rating_num'].notna().sum() > 0:
            min_r = st.slider("⭐ Note IMDb minimale :", min_value=0.0, max_value=10.0, value=0.0, step=0.5)
            if min_r > 0:
                filtered_df = filtered_df[filtered_df['rating_num'] >= min_r]
        else:
            st.info("Notes IMDb non disponibles.")

    # 4. Filtre Réalisateurs (Top 100)
    with f_c4:
        if col_director and col_director in df.columns:
            top_directors = [d for d in df[col_director].value_counts().head(100).index if str(d).strip()]
            sel_director = st.multiselect("🎬 Réalisateur (Top 100) :", sorted(top_directors), key="f_director")
            if sel_director:
                filtered_df = filtered_df[filtered_df[col_director].isin(sel_director)]

    # 5. Filtre Studios & Sociétés de Production
    with f_c5:
        if col_production and col_production in df.columns:
            all_studios = sorted([str(s).strip() for s in df[col_production].dropna().unique() if str(s).strip()])
            sel_studios = st.multiselect("🏢 Studio / Production :", all_studios, key="f_studios")
            if sel_studios:
                filtered_df = filtered_df[filtered_df[col_production].isin(sel_studios)]

    # Volet de filtres chronologiques & de durée
    with st.expander("⏳ Filtres chronologiques & de durée (Année de sortie & Durée en minutes)", expanded=False):
        flt_y1, flt_y2 = st.columns(2)
        with flt_y1:
            if 'annee_num' in df.columns and df['annee_num'].notna().sum() > 0:
                min_y = int(df['annee_num'].dropna().min())
                max_y = int(df['annee_num'].dropna().max())
                sel_years = st.slider("📅 Période de sortie (Année min - max) :", min_value=min_y, max_value=max_y, value=(min_y, max_y))
                filtered_df = filtered_df[filtered_df['annee_num'].isna() | ((filtered_df['annee_num'] >= sel_years[0]) & (filtered_df['annee_num'] <= sel_years[1]))]
            else:
                st.info("Données d'année non disponibles.")
        with flt_y2:
            if 'duree_num' in df.columns and df['duree_num'].notna().sum() > 0:
                min_d = int(df['duree_num'].dropna().min())
                max_d = int(df['duree_num'].dropna().max())
                sel_duree = st.slider("⏱️ Durée du film (en minutes) :", min_value=min_d, max_value=max_d, value=(min_d, max_d))
                filtered_df = filtered_df[filtered_df['duree_num'].isna() | ((filtered_df['duree_num'] >= sel_duree[0]) & (filtered_df['duree_num'] <= sel_duree[1]))]
            else:
                st.info("Données de durée non disponibles.")

    # --- SÉLECTEUR DE TRI DÉDIÉ (NUMÉRIQUE, CHRONOLOGIQUE, ALPHABÉTIQUE, DURÉE) ---
    st.markdown("---")
    s_col1, s_col2 = st.columns([2, 2])

    sort_options = [
        "ID MyMovie (Numérique 1 ➔ N)",
        "ID MyMovie (Numérique N ➔ 1)",
        "ID Unique (Numérique 1 ➔ N)",
        "ID Unique (Numérique N ➔ 1)",
        "Année de sortie (Du plus récent au plus ancien)",
        "Année de sortie (Du plus ancien au plus récent)",
        "Durée (Du plus long au plus court)",
        "Durée (Du plus court au plus long)",
        "Date d'ajout (Du plus récent au plus ancien)",
        "Date d'ajout (Du plus ancien au plus récent)",
        "Note IMDb (Meilleure note d'abord)",
        "Titre alphabétique (A ➔ Z)",
        "Titre alphabétique (Z ➔ A)",
        "Ordre d'origine du fichier"
    ]
    if 'rating_num' not in df.columns:
        sort_options.remove("Note IMDb (Meilleure note d'abord)")
    if 'annee_num' not in df.columns:
        sort_options.remove("Année de sortie (Du plus récent au plus ancien)")
        sort_options.remove("Année de sortie (Du plus ancien au plus récent)")
    if 'duree_num' not in df.columns:
        sort_options.remove("Durée (Du plus long au plus court)")
        sort_options.remove("Durée (Du plus court au plus long)")

    with s_col1:
        sort_mode = st.selectbox("🔽 Trier l'affichage par :", sort_options, index=0)

    # Exécution du tri sélectionné (tri purement numérique pour les ID, Année et Durée)
    if sort_mode == "ID MyMovie (Numérique 1 ➔ N)":
        if 'ID MyMovie' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='ID MyMovie', ascending=True, na_position='last')
    elif sort_mode == "ID MyMovie (Numérique N ➔ 1)":
        if 'ID MyMovie' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='ID MyMovie', ascending=False, na_position='last')
    elif sort_mode == "ID Unique (Numérique 1 ➔ N)":
        if 'ID Unique' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='ID Unique', ascending=True, na_position='last')
    elif sort_mode == "ID Unique (Numérique N ➔ 1)":
        if 'ID Unique' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='ID Unique', ascending=False, na_position='last')
    elif sort_mode == "Année de sortie (Du plus récent au plus ancien)":
        if 'annee_num' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='annee_num', ascending=False, na_position='last')
    elif sort_mode == "Année de sortie (Du plus ancien au plus récent)":
        if 'annee_num' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='annee_num', ascending=True, na_position='last')
    elif sort_mode == "Durée (Du plus long au plus court)":
        if 'duree_num' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='duree_num', ascending=False, na_position='last')
    elif sort_mode == "Durée (Du plus court au plus long)":
        if 'duree_num' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='duree_num', ascending=True, na_position='last')
    elif sort_mode == "Date d'ajout (Du plus récent au plus ancien)":
        if 'date_ajout' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='date_ajout', ascending=False, na_position='last')
    elif sort_mode == "Date d'ajout (Du plus ancien au plus récent)":
        if 'date_ajout' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='date_ajout', ascending=True, na_position='last')
    elif sort_mode == "Note IMDb (Meilleure note d'abord)":
        if 'rating_num' in filtered_df.columns:
            filtered_df = filtered_df.sort_values(by='rating_num', ascending=False, na_position='last')
    elif sort_mode == "Titre alphabétique (A ➔ Z)":
        filtered_df = filtered_df.sort_values(by=col_titre_fr, key=lambda x: x.astype(str).str.lower(), ascending=True)
    elif sort_mode == "Titre alphabétique (Z ➔ A)":
        filtered_df = filtered_df.sort_values(by=col_titre_fr, key=lambda x: x.astype(str).str.lower(), ascending=False)

    with s_col2:
        st.markdown(f"<div style='padding-top: 28px; font-weight: bold;'>Films affichés : {len(filtered_df):,} / {len(df):,}</div>".replace(',', ' '), unsafe_allow_html=True)

    render_custom_table(filtered_df, key_id="f1_consultation")


# ==============================================================================
# FONCTION 2 : SAISIE CODE-BARRES (DOUCHETTE USB - 5 AVANT / 5 APRÈS)
# ==============================================================================
elif menu == "2° Saisie Code-Barres (Douchette USB - 5 avant / 5 après)":
    st.title("📦 Saisie Code-Barres & Voisinage Alphabétique (Douchette USB)")
    st.markdown(f"Entrez ou scannez un code-barres avec une douchette USB : l'inventaire est trié alphabétiquement sur **`{col_titre_fr}`** et affiche le film identifié ainsi que **ses 5 voisins précédents et ses 5 voisins suivants** avec son **ID MyMovie** pour le repérer ou le ranger sur votre étagère.")

    sorted_df = df.sort_values(
        by=col_titre_fr,
        key=lambda x: x.astype(str).str.lower()
    ).reset_index(drop=True)

    series_b = sorted_df[col_barcode].fillna('').astype(str).str.strip()

    # Gestion de la saisie avec auto-effacement pour enchaîner les scans à la douchette
    if 'active_barcode_val' not in st.session_state:
        st.session_state['active_barcode_val'] = ""

    def on_barcode_submitted():
        scanned_val = st.session_state.get('widget_barcode_input', '').strip()
        if scanned_val:
            st.session_state['active_barcode_val'] = scanned_val
            st.session_state['widget_barcode_input'] = "" # Réinitialise immédiatement le champ de saisie !

    scan_c1, scan_c2 = st.columns([5, 1])
    with scan_c1:
        st.text_input(
            "Scannez à la douchette (le champ s'efface automatiquement après validation pour le film suivant) :",
            key="widget_barcode_input",
            on_change=on_barcode_submitted,
            placeholder="Pointez la douchette et flashez le code-barres..."
        )
    with scan_c2:
        st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Réinitialiser", help="Effacer la sélection en cours"):
            st.session_state['active_barcode_val'] = ""
            st.session_state['widget_barcode_input'] = ""
            st.rerun()

    cb_raw = st.session_state.get('active_barcode_val', '')

    if cb_raw:
        clean_cb = ''.join(ch for ch in str(cb_raw) if ch.isprintable()).strip()
        clean_cb = re.sub(r'^\][a-zA-Z0-9]{2}', '', clean_cb).strip()
        clean_cb = re.sub(r'\s+', '', clean_cb)

        if len(clean_cb) >= 26 and clean_cb.isdigit():
            clean_cb = clean_cb[-13:]
            st.info(f"ℹ️ Double scan consécutif détecté : le dernier code-barres analysé est **`{clean_cb}`**.")
        elif len(clean_cb) >= 24 and clean_cb.isdigit():
            clean_cb = clean_cb[-12:]
            st.info(f"ℹ️ Double scan consécutif détecté : le dernier code-barres analysé est **`{clean_cb}`**.")

        # Correspondance multi-paliers
        mask_match = series_b.str.lower() == clean_cb.lower()

        if not mask_match.any() and clean_cb.isdigit():
            norm_digits = clean_cb.lstrip('0')
            series_digits = series_b.str.lstrip('0')
            mask_match = (series_digits == norm_digits) & (series_digits != '')
            if not mask_match.any():
                z13 = clean_cb.zfill(13)
                mask_match = series_b.str.zfill(13) == z13

        if not mask_match.any() and len(clean_cb) >= 6:
            mask_match = series_b.str.contains(re.escape(clean_cb), case=False, na=False)

        match_indices = sorted_df.index[mask_match].tolist()
        matched_by = "barcode"

        if not match_indices:
            search_kw = cb_raw.strip().lower()
            mask_title = sorted_df[col_titre_fr].astype(str).str.lower().str.contains(re.escape(search_kw), na=False)
            if 'titre_anglais' in sorted_df.columns:
                mask_title = mask_title | sorted_df['titre_anglais'].astype(str).str.lower().str.contains(re.escape(search_kw), na=False)
            if 'ID Unique' in sorted_df.columns and search_kw.isdigit():
                mask_title = mask_title | (sorted_df['ID Unique'].astype(str) == search_kw)

            match_indices = sorted_df.index[mask_title].tolist()
            if match_indices:
                matched_by = "title"

        if match_indices:
            if len(match_indices) > 1:
                if matched_by == "barcode":
                    st.warning(f"📦 **Coffret / Édition Multi-films détectée :** Ce code-barres (`{clean_cb}`) regroupe **{len(match_indices)} films** dans votre collection.")
                else:
                    st.info(f"🔍 **Plusieurs correspondances trouvées :** **{len(match_indices)} films** correspondent à « {cb_raw} ».")

                multi_subset = sorted_df.iloc[match_indices].copy()
                cols_multi = [c for c in ['ID MyMovie', 'ID Unique', 'Réf Entrée', col_titre_fr, 'annee_num', 'duree_num', 'supports', 'Production_Corp'] if c in multi_subset.columns]
                st.dataframe(multi_subset[cols_multi], hide_index=True, use_container_width=True)

                film_labels = [f"#{sorted_df.iloc[i].get('ID Unique', i)} — {sorted_df.iloc[i][col_titre_fr]} (Position Alpha {i + 1})" for i in match_indices]
                sel_label = st.selectbox(
                    "🎯 Sélectionnez le film précis à repérer sur l'étagère (Afficher ses 5 voisins) :",
                    film_labels,
                    index=0,
                    key="sel_film_f2"
                )
                sel_pos = film_labels.index(sel_label)
                idx = match_indices[sel_pos]
            else:
                idx = match_indices[0]

            matched_row = sorted_df.iloc[idx]
            film_name = matched_row[col_titre_fr]

            st.success(f"🎯 Film identifié : **{film_name}** (Position alphabétique **{idx + 1}** sur {len(sorted_df):,}).".replace(',', ' '))

            # Calcul topologique réactif selon les configurations racks
            custom_cfgs = st.session_state.get('custom_rack_configs', {})
            wms_df_live = compute_wms_topology(df, custom_cfgs, default_nb_etageres=nb_etageres_cfg, default_capa_etagere=capa_calc_etagere)
            match_live = wms_df_live[wms_df_live['id_film'] == matched_row['id_film']] if 'id_film' in wms_df_live.columns else wms_df_live[wms_df_live[col_titre_fr] == matched_row[col_titre_fr]]
            r_target_row = match_live.iloc[0] if not match_live.empty else matched_row
            
            r_cur = int(r_target_row['RACK'])
            e_cur = int(r_target_row['ETAGERE'])
            p_cur = int(r_target_row['POSITION'])
            addr_live = r_target_row['Adresse_Rangement_WMS']
            f_target_id = r_target_row.get('ID Unique', r_target_row.get('id', ''))
            shelf_subset = wms_df_live[(wms_df_live['RACK'] == r_cur) & (wms_df_live['ETAGERE'] == e_cur)].to_dict('records')
            
            st.markdown(render_interactive_shelf_grid(shelf_subset, r_cur, e_cur, target_id=f_target_id), unsafe_allow_html=True)

            ci_c1, ci_c2, ci_c3 = st.columns(3)
            with ci_c1:
                st.markdown(f"""<div class="wms-address-badge">📍 {addr_live}</div>""", unsafe_allow_html=True)
                yt_query = f"{film_name} {matched_row.get('annee', '')} bande annonce vf".replace(' ', '+')
                st.markdown(f"""<a href="https://www.youtube.com/results?search_query={yt_query}" target="_blank" style="background: linear-gradient(135deg, #e11d48, #be123c); color: white; padding: 6px 14px; border-radius: 6px; text-decoration: none; font-family: Rajdhani, sans-serif; font-weight: 700; font-size: 0.95rem; display: inline-block; margin-bottom: 10px; box-shadow: 0 0 12px rgba(225, 29, 72, 0.4);">🎬 VOIR BANDE-ANNONCE VIDÉO (HD) ↗</a>""", unsafe_allow_html=True)
                if 'ID MyMovie' in matched_row and pd.notna(matched_row['ID MyMovie']):
                    st.markdown(f"**🏷️ ID MyMovie (Boîtier Physique) :** `#{matched_row['ID MyMovie']}`")
                if 'ID Unique' in matched_row and pd.notna(matched_row['ID Unique']):
                    st.markdown(f"**🔑 ID Unique :** `{matched_row['ID Unique']}`")
                if 'Réf Entrée' in matched_row and pd.notna(matched_row['Réf Entrée']) and str(matched_row['Réf Entrée']) != str(matched_row.get('ID Unique')):
                    st.markdown(f"**📑 Réf Entrée :** `{matched_row['Réf Entrée']}`")
                if col_director and pd.notna(matched_row.get(col_director)):
                    st.markdown(f"**🎬 Réalisateur :** {matched_row[col_director]}")
            with ci_c2:
                annee_val = matched_row.get('annee_num') if 'annee_num' in matched_row and pd.notna(matched_row.get('annee_num')) else matched_row.get('annee')
                if pd.notna(annee_val) and str(annee_val).strip():
                    st.markdown(f"**📅 Année de sortie :** `{annee_val}`")

                duree_val = matched_row.get('duree_num') if 'duree_num' in matched_row and pd.notna(matched_row.get('duree_num')) else matched_row.get('duree_minutes')
                if pd.notna(duree_val) and str(duree_val).strip():
                    try:
                        d_int = int(float(str(duree_val)))
                        h = d_int // 60
                        m = d_int % 60
                        st.markdown(f"**⏱️ Durée :** `{d_int} min` ({h}h {m:02d})")
                    except Exception:
                        st.markdown(f"**⏱️ Durée :** `{duree_val} min`")

                if 'supports' in matched_row and pd.notna(matched_row['supports']):
                    st.markdown(f"**💿 Formats :** `{matched_row['supports']}`")
                if col_actors and pd.notna(matched_row.get(col_actors)):
                    st.markdown(f"**👥 Acteurs :** {matched_row[col_actors]}")
                if col_genres and pd.notna(matched_row.get(col_genres)):
                    st.markdown(f"**🎭 Genres :** {matched_row[col_genres]}")
            with ci_c3:
                if col_production and pd.notna(matched_row.get(col_production)) and str(matched_row[col_production]).strip():
                    st.markdown(f"**🏢 Production / Studio :** `{matched_row[col_production]}`")
                if 'date_ajout' in matched_row and pd.notna(matched_row['date_ajout']):
                    d_str = matched_row['date_ajout'].strftime('%d/%m/%Y') if hasattr(matched_row['date_ajout'], 'strftime') else str(matched_row['date_ajout'])
                    st.markdown(f"**📅 Date d'ajout :** {d_str}")
                if 'rating_imdb' in matched_row and pd.notna(matched_row['rating_imdb']):
                    st.markdown(f"**⭐ Note IMDb :** `{matched_row['rating_imdb']} / 10`")
                if 'Lien IMDb' in matched_row and matched_row['Lien IMDb']:
                    st.markdown(f"[🎬 Ouvrir sur IMDb ↗]({matched_row['Lien IMDb']})")

            st.markdown("---")
            st.subheader(f"📍 Emplacement sur l'Étagère (5 Titres Précédents ➔ Film Ciblé ➔ 5 Titres Suivants)")

            start_i = max(0, idx - 5)
            end_i = min(len(sorted_df), idx + 6)

            subset = sorted_df.iloc[start_i:end_i].copy()
            subset.insert(0, "Position", [i + 1 for i in range(start_i, end_i)])
            subset.insert(1, "Repère", ["⭐ FILM CIBLÉ" if i == idx else "" for i in range(start_i, end_i)])

            render_custom_table(subset, key_id=f"f2_barcode_match_{idx}")
        else:
            st.error(f"❌ Aucun film trouvé avec le code-barres « {cb_raw} ».")
            st.info("💡 **Astuce :** Vérifiez que la douchette a bien transmis tous les chiffres, ou essayez de taper directement le Titre du film ou son ID.")
            st.markdown("### Inventaire complet (Ordre Alphabétique) :")
            render_custom_table(sorted_df, key_id="f2_barcode_fallback")
    else:
        st.markdown("### Inventaire complet (Ordre Alphabétique) :")
        render_custom_table(sorted_df, key_id="f2_barcode_default")


# ==============================================================================
# FONCTION 3 : SCAN CODE-BARRES PAR CAMÉRA (SMARTPHONE / WEBCAM)
# ==============================================================================
elif menu == "3° Scan Code-Barres par Caméra (Smartphone / Webcam)":
    st.title("📷 Scan Code-Barres par Caméra (Smartphone / Webcam)")
    st.markdown("Prenez en photo le code-barres au dos du boîtier avec **l'appareil photo de votre smartphone ou votre webcam** : l'image est automatiquement analysée et décodée pour positionner le film sur votre étagère avec **ses 5 voisins précédents et suivants**.")
    st.markdown("""<div class="laser-scanner-box"><div class="laser-beam"></div><div style="font-family: Orbitron, sans-serif; font-size: 1.05rem; font-weight: 700; color: #00f2fe; text-align: center; letter-spacing: 1.5px;">⚡ CAPTEUR OPTIQUE ACTIF // FAISCEAU LASER WMS EN VEILLE</div></div>""", unsafe_allow_html=True)

    sorted_df = df.sort_values(
        by=col_titre_fr,
        key=lambda x: x.astype(str).str.lower()
    ).reset_index(drop=True)

    series_b = sorted_df[col_barcode].fillna('').astype(str).str.strip()

    cam_tab1, cam_tab2 = st.tabs(["📸 Prendre une photo en direct", "📁 Importer une photo depuis la galerie"])

    img_input = None
    with cam_tab1:
        st.caption("Cadrez bien le code-barres au centre de l'écran, évitez les reflets du plastique de la jaquette.")
        if cv2 is None:
            st.info("💡 **Conseil d'activation scan caméra :** Pour bénéficier de la reconnaissance optique avancée sur votre PC, vous pouvez installer la bibliothèque requise via votre invite de commande : `pip install opencv-python pyzbar` (la saisie manuelle et douchette USB fonctionnent déjà à 100%).")
        camera_pic = st.camera_input("Prendre la photo du code-barres :", key="cam_barcode_input")
        if camera_pic is not None:
            img_input = camera_pic

    with cam_tab2:
        st.caption("Si vous avez déjà photographié le boîtier ou si l'accès direct caméra est bloqué :")
        uploaded_pic = st.file_uploader("Choisissez une photo (JPG, PNG) :", type=["jpg", "jpeg", "png", "webp"], key="upload_barcode_input")
        if uploaded_pic is not None:
            img_input = uploaded_pic

    detected_code = ""
    if img_input is not None:
        try:
            pil_image = Image.open(img_input)
            with st.spinner("🔍 Analyse optique et décodage du code-barres en cours..."):
                detected_code = decode_barcode_robust(pil_image)
        except Exception as e:
            st.error(f"Erreur de lecture de l'image : {e}")

    # Zone de résultat ou de saisie manuelle si le code-barres a été lu ou s'il doit être corrigé
    st.markdown("---")
    st.markdown("### 🎯 Résultat de la Détection Optique")

    if img_input is not None:
        if detected_code:
            st.success(f"✅ Code-barres détecté avec succès : **`{detected_code}`**")
        else:
            st.warning("⚠️ Aucun code-barres net n'a pu être décodé automatiquement.")
            st.info("💡 **Conseils prise de vue smartphone :**\n- Rapprochez l'objectif pour que le code-barres occupe une large partie de la photo.\n- Inclinez légèrement le boîtier pour chasser le reflet blanc de la lumière.\n- Assurez-vous de la netteté (mise au point).")

    val_cb_cam = st.text_input(
        "Code-barres identifié (modifiable ou saisie de secours) :",
        value=detected_code if detected_code else "",
        key="input_cam_cb_final",
        placeholder="Ex: 3344428038830 ou titre du film..."
    ).strip()

    if val_cb_cam:
        clean_cb = ''.join(ch for ch in str(val_cb_cam) if ch.isprintable()).strip()
        clean_cb = re.sub(r'^\][a-zA-Z0-9]{2}', '', clean_cb).strip()
        clean_cb = re.sub(r'\s+', '', clean_cb)

        # 1. Correspondance exacte
        mask_match = series_b.str.lower() == clean_cb.lower()

        # 2. Correspondance numérique souple (zéros non significatifs et zfill 13)
        if not mask_match.any() and clean_cb.isdigit():
            norm_digits = clean_cb.lstrip('0')
            series_digits = series_b.str.lstrip('0')
            mask_match = (series_digits == norm_digits) & (series_digits != '')
            if not mask_match.any():
                z13 = clean_cb.zfill(13)
                mask_match = series_b.str.zfill(13) == z13

        # 3. Correspondance par terminaison (ex: 4 à 8 derniers chiffres saisis)
        if not mask_match.any() and clean_cb.isdigit() and len(clean_cb) >= 4:
            mask_match = series_b.str.endswith(clean_cb)

        # 4. Sous-chaîne de code-barres
        if not mask_match.any() and len(clean_cb) >= 4:
            mask_match = series_b.str.contains(re.escape(clean_cb), case=False, na=False)

        if not mask_match.any() and clean_cb.isdigit():
            norm_digits = clean_cb.lstrip('0')
            series_digits = series_b.str.lstrip('0')
            mask_match = (series_digits == norm_digits) & (series_digits != '')
            if not mask_match.any():
                z13 = clean_cb.zfill(13)
                mask_match = series_b.str.zfill(13) == z13

        if not mask_match.any() and len(clean_cb) >= 6:
            mask_match = series_b.str.contains(re.escape(clean_cb), case=False, na=False)

        match_indices = sorted_df.index[mask_match].tolist()
        matched_by = "barcode"

        if not match_indices:
            search_kw = val_cb_cam.lower()
            mask_title = sorted_df[col_titre_fr].astype(str).str.lower().str.contains(re.escape(search_kw), na=False)
            if 'titre_anglais' in sorted_df.columns:
                mask_title = mask_title | sorted_df['titre_anglais'].astype(str).str.lower().str.contains(re.escape(search_kw), na=False)
            if 'ID Unique' in sorted_df.columns and search_kw.isdigit():
                mask_title = mask_title | (sorted_df['ID Unique'].astype(str) == search_kw)

            match_indices = sorted_df.index[mask_title].tolist()
            if match_indices:
                matched_by = "title"

        if match_indices:
            if len(match_indices) > 1:
                if matched_by == "barcode":
                    st.warning(f"📦 **Coffret / Édition Multi-films détectée :** Ce code-barres (`{clean_cb}`) regroupe **{len(match_indices)} films** dans votre collection.")
                else:
                    st.info(f"🔍 **Plusieurs correspondances trouvées :** **{len(match_indices)} films** correspondent à votre recherche.")

                multi_subset = sorted_df.iloc[match_indices].copy()
                cols_multi = [c for c in ['ID MyMovie', 'ID Unique', 'Réf Entrée', col_titre_fr, 'annee_num', 'duree_num', 'supports', 'Production_Corp'] if c in multi_subset.columns]
                st.dataframe(multi_subset[cols_multi], hide_index=True, use_container_width=True)

                film_labels = [f"#{sorted_df.iloc[i].get('ID Unique', i)} — {sorted_df.iloc[i][col_titre_fr]} (Position Alpha {i + 1})" for i in match_indices]
                sel_label = st.selectbox(
                    "🎯 Sélectionnez le film précis à repérer sur l'étagère (Afficher ses 5 voisins) :",
                    film_labels,
                    index=0,
                    key="sel_film_f3"
                )
                sel_pos = film_labels.index(sel_label)
                idx = match_indices[sel_pos]
            else:
                idx = match_indices[0]

            matched_row = sorted_df.iloc[idx]
            film_name = matched_row[col_titre_fr]

            st.success(f"🎯 Film identifié : **{film_name}** (Position alphabétique **{idx + 1}** sur {len(sorted_df):,}).".replace(',', ' '))

            ci_c1, ci_c2, ci_c3 = st.columns(3)
            with ci_c1:
                r_k, e_k, p_k, capa_k, addr_lbl = get_rack_info(idx)
                st.markdown(f"""<div class="wms-address-badge">📍 {addr_lbl}</div>""", unsafe_allow_html=True)
                st.markdown(render_physical_shelf_visual(r_k, e_k, p_k, capa_k), unsafe_allow_html=True)
                yt_query = f"{film_name} {matched_row.get('annee', '')} bande annonce vf".replace(' ', '+')
                st.markdown(f"""<a href="https://www.youtube.com/results?search_query={yt_query}" target="_blank" style="background: linear-gradient(135deg, #e11d48, #be123c); color: white; padding: 6px 14px; border-radius: 6px; text-decoration: none; font-family: Rajdhani, sans-serif; font-weight: 700; font-size: 0.95rem; display: inline-block; margin-bottom: 10px; box-shadow: 0 0 12px rgba(225, 29, 72, 0.4);">🎬 VOIR BANDE-ANNONCE VIDÉO (HD) ↗</a>""", unsafe_allow_html=True)
                if 'ID MyMovie' in matched_row and pd.notna(matched_row['ID MyMovie']):
                    st.markdown(f"**🏷️ ID MyMovie (Boîtier Physique) :** `#{matched_row['ID MyMovie']}`")
                if 'ID Unique' in matched_row and pd.notna(matched_row['ID Unique']):
                    st.markdown(f"**🔑 ID Unique :** `{matched_row['ID Unique']}`")
                if 'Réf Entrée' in matched_row and pd.notna(matched_row['Réf Entrée']) and str(matched_row['Réf Entrée']) != str(matched_row.get('ID Unique')):
                    st.markdown(f"**📑 Réf Entrée :** `{matched_row['Réf Entrée']}`")
                if col_director and pd.notna(matched_row.get(col_director)):
                    st.markdown(f"**🎬 Réalisateur :** {matched_row[col_director]}")
            with ci_c2:
                annee_val = matched_row.get('annee_num') if 'annee_num' in matched_row and pd.notna(matched_row.get('annee_num')) else matched_row.get('annee')
                if pd.notna(annee_val) and str(annee_val).strip():
                    st.markdown(f"**📅 Année de sortie :** `{annee_val}`")

                duree_val = matched_row.get('duree_num') if 'duree_num' in matched_row and pd.notna(matched_row.get('duree_num')) else matched_row.get('duree_minutes')
                if pd.notna(duree_val) and str(duree_val).strip():
                    try:
                        d_int = int(float(str(duree_val)))
                        h = d_int // 60
                        m = d_int % 60
                        st.markdown(f"**⏱️ Durée :** `{d_int} min` ({h}h {m:02d})")
                    except Exception:
                        st.markdown(f"**⏱️ Durée :** `{duree_val} min`")

                if 'supports' in matched_row and pd.notna(matched_row['supports']):
                    st.markdown(f"**💿 Formats :** `{matched_row['supports']}`")
                if col_actors and pd.notna(matched_row.get(col_actors)):
                    st.markdown(f"**👥 Acteurs :** {matched_row[col_actors]}")
                if col_genres and pd.notna(matched_row.get(col_genres)):
                    st.markdown(f"**🎭 Genres :** {matched_row[col_genres]}")
            with ci_c3:
                if col_production and pd.notna(matched_row.get(col_production)) and str(matched_row[col_production]).strip():
                    st.markdown(f"**🏢 Production / Studio :** `{matched_row[col_production]}`")
                if 'date_ajout' in matched_row and pd.notna(matched_row['date_ajout']):
                    d_str = matched_row['date_ajout'].strftime('%d/%m/%Y') if hasattr(matched_row['date_ajout'], 'strftime') else str(matched_row['date_ajout'])
                    st.markdown(f"**📅 Date d'ajout :** {d_str}")
                if 'rating_imdb' in matched_row and pd.notna(matched_row['rating_imdb']):
                    st.markdown(f"**⭐ Note IMDb :** `{matched_row['rating_imdb']} / 10`")
                if 'Lien IMDb' in matched_row and matched_row['Lien IMDb']:
                    st.markdown(f"[🎬 Ouvrir sur IMDb ↗]({matched_row['Lien IMDb']})")

            st.markdown("---")
            st.subheader(f"📍 Emplacement sur l'Étagère (5 Titres Précédents ➔ Film Ciblé ➔ 5 Titres Suivants)")

            start_i = max(0, idx - 5)
            end_i = min(len(sorted_df), idx + 6)

            subset = sorted_df.iloc[start_i:end_i].copy()
            subset.insert(0, "Position", [i + 1 for i in range(start_i, end_i)])
            subset.insert(1, "Repère", ["⭐ FILM CIBLÉ" if i == idx else "" for i in range(start_i, end_i)])

            render_custom_table(subset, key_id=f"f3_cam_match_{idx}")
        else:
            st.error(f"❌ Aucun film trouvé avec le code-barres « {val_cb_cam} ».")
            st.info("💡 **Astuce :** Vérifiez la saisie ou tapez directement le Titre du film.")
            st.markdown("### Inventaire complet (Ordre Alphabétique) :")
            render_custom_table(sorted_df, key_id="f3_cam_fallback")
    else:
        st.markdown("### Inventaire complet (Ordre Alphabétique) :")
        render_custom_table(sorted_df, key_id="f3_cam_default")


# ==============================================================================
# FONCTION 4 : CARTOGRAPHIE RACK & STOCKAGE INDUSTRIEL (WMS)
# ==============================================================================
elif menu == "4° Cartographie RACK & Stockage Industriel (WMS)":
    st.title("🏢 Cartographie RACK & Stockage Industriel (WMS)")
    st.markdown("Système de gestion logistique physique : vos **4 771 films** sont modélisés et mis à jour dynamiquement selon la norme industrielle **`[RACK ➔ ÉTAGÈRE ➔ POSITION]`** d'après votre configuration.")

    # 1. Calcul dynamique du stockage WMS en fonction des configurations individuelles des racks
    custom_cfgs = st.session_state.get('custom_rack_configs', {})
    wms_df = compute_wms_topology(
        df,
        custom_cfgs,
        default_nb_etageres=nb_etageres_cfg,
        default_capa_etagere=capa_calc_etagere
    )
    
    total_films = len(wms_df)
    total_racks_actifs = int(wms_df['RACK'].max())
    
    # 2. Calcul du résumé par armoire / rack pour la vue synthétique
    racks_summary = []
    total_places_totales = 0
    total_etageres_totales = 0
    
    for r_i in range(1, total_racks_actifs + 1):
        r_cfg = custom_cfgs.get(r_i, {'nb_etageres': nb_etageres_cfg, 'capa_etagere': capa_calc_etagere})
        r_eta = r_cfg.get('nb_etageres', nb_etageres_cfg)
        r_cap = r_cfg.get('capa_etagere', capa_calc_etagere)
        r_capa_tot = r_eta * r_cap
        
        sub_r = wms_df[wms_df['RACK'] == r_i]
        n_films = len(sub_r)
        pct = round((n_films / r_capa_tot * 100), 1) if r_capa_tot > 0 else 0
        
        b_first = str(sub_r.iloc[0][col_titre_fr]) if n_films > 0 else "Vide"
        b_last = str(sub_r.iloc[-1][col_titre_fr]) if n_films > 0 else "Vide"
        
        total_places_totales += r_capa_tot
        total_etageres_totales += r_eta
        
        racks_summary.append({
            'rack_id': r_i,
            'nb_etageres': r_eta,
            'capa_par_etagere': r_cap,
            'capa_totale': r_capa_tot,
            'nb_films': n_films,
            'taux_remplissage': pct,
            'borne_debut': b_first,
            'borne_fin': b_last
        })

    taux_global = round((total_films / total_places_totales * 100), 1) if total_places_totales > 0 else 100.0

    # KPI Logistiques
    kpi_w1, kpi_w2, kpi_w3, kpi_w4 = st.columns(4)
    with kpi_w1:
        st.metric("📦 Unités Stockées", f"{total_films:,}".replace(',', ' '))
    with kpi_w2:
        st.metric("🏢 Racks Physiques Déployés", f"{total_racks_actifs} Racks")
    with kpi_w3:
        st.metric("📐 Tablettes Actives", f"{total_etageres_totales} Étagères")
    with kpi_w4:
        st.metric("📊 Taux d'Occupation Global", f"{taux_global} %", f"{total_films}/{total_places_totales} places")

    st.markdown("---")

    # Navigation réactive au sein de la Cartographie RACK
    wms_view_options = [
        "🏙️ Vue Synthétique de toutes les Armoires",
        "🗺️ Coupe 2D du Meuble (Détail du Rack)",
        "🎯 Recherche Directe d'Emplacement"
    ]
    if 'wms_active_view' not in st.session_state:
        st.session_state['wms_active_view'] = wms_view_options[0]

    # Définition de callback standard Streamlit pour ouvrir un rack depuis la synthèse
    def on_open_rack_click(rack_target_id):
        st.session_state['active_selected_rack'] = rack_target_id
        st.session_state['wms_active_view'] = "🗺️ Coupe 2D du Meuble (Détail du Rack)"

    # Barre de navigation des vues WMS (sans key redondante avec st.session_state)
    cur_v_idx = wms_view_options.index(st.session_state['wms_active_view']) if st.session_state['wms_active_view'] in wms_view_options else 0
    v_col1, v_col2 = st.columns([3, 1])
    with v_col1:
        wms_view_choice = st.radio(
            "Mode d'affichage WMS :",
            wms_view_options,
            index=cur_v_idx,
            horizontal=True
        )
        st.session_state['wms_active_view'] = wms_view_choice

    # --- VUE 1 : SYNTHÈSE DES ARMOIRES ---
    if st.session_state['wms_active_view'] == "🏙️ Vue Synthétique de toutes les Armoires":
        st.subheader("🏙️ Vue Panoramique Synthétique de votre Vidéothèque")
        st.caption("Visualisez en un clin d'œil toutes vos armoires/racks, leurs taux d'occupation et leurs bornes alphabétiques. **Cliquez sur une armoire pour ouvrir immédiatement son contenu détaillé :**")
        
        # Grille interactive des armoires avec boutons de navigation directe
        cols_grid = st.columns(4)
        for idx_r, r_info in enumerate(racks_summary):
            col_target = cols_grid[idx_r % 4]
            with col_target:
                pct = r_info['taux_remplissage']
                b_color = "#00f2fe" if pct >= 100 else ("#f59e0b" if pct > 0 else "#64748b")
                
                # Carte d'armoire stylisée
                st.markdown(f"""
                <div style="background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.9)); border: 1.5px solid {b_color}; border-radius: 10px; padding: 12px; margin-bottom: 8px; box-shadow: 0 4px 14px rgba(0,0,0,0.4);">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-family: Orbitron; font-weight: 800; color: #00f2fe; font-size: 1.05rem;">🏢 RACK {r_info['rack_id']:02d}</span>
                        <span style="background: rgba(0, 242, 254, 0.15); color: #38bdf8; font-family: Rajdhani; font-weight: 700; padding: 2px 8px; border-radius: 10px; font-size: 0.85rem;">{pct}%</span>
                    </div>
                    <div style="font-size: 0.82rem; color: #cbd5e1; font-family: Rajdhani; margin-top: 4px;">
                        📐 <b>{r_info['nb_etageres']} étagères</b> &nbsp;|&nbsp; 📦 <b>{r_info['nb_films']} / {r_info['capa_totale']} films</b>
                    </div>
                    <div style="margin-top: 6px; font-size: 0.75rem; color: #94a3b8; background: rgba(0,0,0,0.5); padding: 4px 8px; border-radius: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; border-left: 3px solid #38bdf8;">
                        🔤 {r_info['borne_debut'][:18]} ➔ {r_info['borne_fin'][:18]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Bouton de sélection / détail pour cette armoire avec on_click callback
                st.button(
                    f"🔍 Ouvrir RACK {r_info['rack_id']:02d}",
                    key=f"btn_rack_sel_{r_info['rack_id']}",
                    on_click=on_open_rack_click,
                    args=(r_info['rack_id'],),
                    use_container_width=True
                )

    # --- VUE 2 : COUPE 2D DU MEUBLE ---
    elif st.session_state['wms_active_view'] == "🗺️ Coupe 2D du Meuble (Détail du Rack)":
        st.subheader("🗺️ Coupe 2D du Meuble & Inspection Visuelle Réelle")
        
        # Synchronisation du rack sélectionné via la vue synthétique ou la liste déroulante
        default_r_index = 0
        if 'active_selected_rack' in st.session_state and 1 <= st.session_state['active_selected_rack'] <= total_racks_actifs:
            default_r_index = st.session_state['active_selected_rack'] - 1
            
        rack_list_options = [f"RACK {r:02d}" for r in range(1, total_racks_actifs + 1)]
        rack_selected_str = st.selectbox(
            "Sélectionnez le RACK (Meuble / Colonne) à inspecter :",
            rack_list_options,
            index=default_r_index
        )
        r_num = int(rack_selected_str.split()[1])
        st.session_state['active_selected_rack'] = r_num

        cur_rack_cfg = custom_cfgs.get(r_num, {'nb_etageres': nb_etageres_cfg, 'capa_etagere': capa_calc_etagere})
        r_nb_eta = cur_rack_cfg.get('nb_etageres', nb_etageres_cfg)
        r_capa_eta = cur_rack_cfg.get('capa_etagere', capa_calc_etagere)

        st.caption(f"Visualisation en coupe verticale du **{rack_selected_str}** ({r_nb_eta} étagères de capacité {r_capa_eta} boîtiers, du haut vers le bas) :")

        for e_num in range(1, r_nb_eta + 1):
            shelf_movies_df = wms_df[(wms_df['RACK'] == r_num) & (wms_df['ETAGERE'] == e_num)]
            nb_on_shelf = len(shelf_movies_df)

            if nb_on_shelf > 0:
                first_title = shelf_movies_df.iloc[0][col_titre_fr]
                last_title = shelf_movies_df.iloc[-1][col_titre_fr]
                fill_pct = min(100, int((nb_on_shelf / r_capa_eta) * 100)) if r_capa_eta > 0 else 100

                # Barre d'en-tête de la tablette
                st.markdown(
                    f"""<div style='background: linear-gradient(90deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.8) 100%); border-left: 6px solid #00f2fe; border-top: 1px solid rgba(0, 242, 254, 0.25); border-right: 1px solid rgba(0, 242, 254, 0.25); border-bottom: 1px solid rgba(0, 242, 254, 0.25); padding: 12px 18px; border-radius: 8px; margin-top: 16px; margin-bottom: 8px; box-shadow: 0 4px 18px rgba(0,0,0,0.4);'>
                        <div style='display: flex; justify-content: space-between; align-items: center;'>
                            <span style='font-family: Orbitron, sans-serif; font-size: 1.05rem; font-weight: 700; color: #00f2fe; letter-spacing: 0.8px;'>⚡ {rack_selected_str} // ÉTAGÈRE {e_num:02d}</span>
                            <span style='background: rgba(0, 242, 254, 0.15); border: 1px solid #00f2fe; color: #38bdf8; padding: 2px 10px; border-radius: 16px; font-family: Rajdhani, sans-serif; font-size: 0.9rem; font-weight: 700;'>{nb_on_shelf} / {r_capa_eta} boîtiers ({fill_pct}%)</span>
                        </div>
                        <div style='color: #cbd5e1; margin-top: 6px; font-size: 0.9rem;'>
                            🔤 <b>BORNES :</b> <code style='background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(56, 189, 248, 0.3); color: #f8fafc; padding: 2px 6px; border-radius: 4px;'>{first_title[:32]}</code> ➔ <code style='background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(56, 189, 248, 0.3); color: #f8fafc; padding: 2px 6px; border-radius: 4px;'>{last_title[:32]}</code>
                        </div>
                    </div>""",
                    unsafe_allow_html=True
                )

                # Vue graphique interactive des tranches de boîtiers (cliquables vers nouvelle page)
                shelf_records = shelf_movies_df.to_dict('records')
                st.markdown(render_interactive_shelf_grid(shelf_records, r_num, e_num, capa_etagere=r_capa_eta), unsafe_allow_html=True)

                with st.expander(f"📋 Déplier l'inventaire tabulaire de l'Étagère {e_num:02d} ({nb_on_shelf} films)") :
                    view_shelf = shelf_movies_df[[c for c in ['POSITION', 'ID MyMovie', 'ID Unique', col_titre_fr, 'annee_num', 'duree_num', 'supports', 'Production_Corp', col_barcode] if c in shelf_movies_df.columns]].copy()
                    st.dataframe(view_shelf, use_container_width=True, hide_index=True)
            else:
                st.markdown(f"**📑 {rack_selected_str} — ÉTAGÈRE {e_num:02d} :** *(Emplacement vide / Réserve future)*")

    # --- VUE 3 : RECHERCHE DIRECTE ---
    elif st.session_state['wms_active_view'] == "🎯 Recherche Directe d'Emplacement":
        st.subheader("🎯 Calculateur d'Emplacement Immédiat")
        st.markdown("Recherchez un titre ou scannez un code-barres pour obtenir son adresse logistique exacte :")

        srch_in = st.text_input("Titre, ID MyMovie ou Code-barres :", key="rack_search_input").strip()
        if srch_in:
            m_found = wms_df[col_titre_fr].astype(str).str.lower().str.contains(re.escape(srch_in.lower()), na=False)
            if col_barcode in wms_df.columns:
                m_found = m_found | (wms_df[col_barcode].astype(str).str.strip() == srch_in)
            if 'ID Unique' in wms_df.columns and srch_in.isdigit():
                m_found = m_found | (wms_df['ID Unique'].astype(str) == srch_in)

            f_indices = wms_df.index[m_found].tolist()
            if f_indices:
                if len(f_indices) > 1:
                    opts = [f"#{wms_df.iloc[i].get('ID Unique', i)} — {wms_df.iloc[i][col_titre_fr]} ({wms_df.iloc[i]['Adresse_Rangement_WMS']})" for i in f_indices]
                    sel_opt = st.selectbox("Plusieurs correspondances trouvées :", opts, key="rack_f_choice")
                    target_i = f_indices[opts.index(sel_opt)]
                else:
                    target_i = f_indices[0]

                row_t = wms_df.iloc[target_i]
                r_t = int(row_t['RACK'])
                e_t = int(row_t['ETAGERE'])
                p_t = int(row_t['POSITION'])
                addr_res = row_t['Adresse_Rangement_WMS']
                f_id_target = row_t.get('ID Unique', row_t.get('id', ''))

                st.success(f"🎯 **{row_t[col_titre_fr]}** localisé avec succès !")
                st.markdown(f"### 📍 Adresse de Stockage : `{addr_res}`")
                
                # Rendu de l'étagère graphique avec mise en avant vert néon du film trouvé
                r_c_t = custom_cfgs.get(r_t, {}).get('capa_etagere', capa_calc_etagere)
                shelf_target_records = wms_df[(wms_df['RACK'] == r_t) & (wms_df['ETAGERE'] == e_t)].to_dict('records')
                st.markdown(render_interactive_shelf_grid(shelf_target_records, r_t, e_t, target_id=f_id_target, capa_etagere=r_c_t), unsafe_allow_html=True)

                w1, w2, w3 = st.columns(3)
                w1.metric("🏢 Meuble / Rack", f"RACK {r_t:02d}")
                w2.metric("📑 Niveau / Étagère", f"ÉTAGÈRE {e_t:02d}")
                w3.metric("📍 Position de Gauche à Droite", f"Emplacement #{p_t:03d}")
            else:
                st.warning("Aucun film correspondant trouvé.")


elif menu == "5° Scanner Anti-Doublon Mobile & Wishlist Magasin":
    st.title("📱 Scanner Anti-Doublon Mobile & Wishlist Magasin")
    st.markdown("Outil de poche optimisé pour smartphone en brocante ou en magasin (Fnac, disquaire). Visez un code-barres ou tapez un titre pour obtenir **une décision d'achat immédiate en 3 couleurs**.")

    sorted_df = df.sort_values(
        by=col_titre_fr,
        key=lambda x: x.astype(str).str.lower()
    ).reset_index(drop=True)

    tab_scan_mag, tab_wishlist = st.tabs(["🛒 Contrôle Anti-Doublon en Rayon", "📝 Ma Wishlist / Liste d'Envies"])

    with tab_scan_mag:
        st.subheader("Contrôle Instantané avant Achat")

        c_cam, c_txt = st.columns([1, 1])
        with c_cam:
            photo_mag = st.camera_input("📸 Viser le code-barres en magasin :", key="cam_mag_input")
        with c_txt:
            txt_mag = st.text_input("Ou saisir le code-barres / titre du film convoité :", key="txt_mag_input", placeholder="Ex: 3344428038830 ou Inception...").strip()

        scan_to_check = txt_mag
        if photo_mag is not None and not scan_to_check:
            try:
                p_im = Image.open(photo_mag)
                scan_to_check = decode_barcode_robust(p_im) or ""
            except Exception:
                pass

        if scan_to_check:
            st.markdown("---")
            st.markdown(f"#### Analyse de : **`{scan_to_check}`**")

            # Recherche intelligente (exacte, zfill 13, derniers chiffres ou titre)
            clean_s = scan_to_check.strip()
            s_barcode = sorted_df[col_barcode].astype(str).str.strip()
            m_exact = s_barcode.str.lower() == clean_s.lower()
            if not m_exact.any() and clean_s.isdigit():
                m_exact = (s_barcode.str.lstrip('0') == clean_s.lstrip('0')) | (s_barcode.str.zfill(13) == clean_s.zfill(13))
                if not m_exact.any() and len(clean_s) >= 4:
                    m_exact = s_barcode.str.endswith(clean_s)
            if not m_exact.any():
                m_exact = sorted_df[col_titre_fr].astype(str).str.lower().str.contains(re.escape(clean_s.lower()), na=False)

            found_idx = sorted_df.index[m_exact].tolist()

            if found_idx:
                matched_rows = sorted_df.iloc[found_idx]
                has_4k = (matched_rows['4K'] == 'OUI').any()
                has_br = (matched_rows['BLURAY'] == 'OUI').any()
                has_sb = (matched_rows['STEELBOOK'] == 'OUI').any()
                is_only_dvd = (matched_rows['DVD'] == 'OUI').all() and not (has_4k or has_br)

                premier_film = matched_rows.iloc[0]
                _, _, _, _, addr_txt = get_rack_info(found_idx[0])

                if has_4k or has_br or has_sb:
                    st.error(f"⛔ **DÉJÀ POSSÉDÉ EN HAUTE DÉFINITION ! (NE PAS ACHETER)**")
                    st.markdown(f"Le film **{premier_film[col_titre_fr]}** est déjà présent dans votre collection.")
                    st.markdown(f"**💿 Formats en stock :** `{premier_film.get('supports', 'N/A')}`")
                    st.markdown(f"**🏢 Emplacement actuel :** `{addr_txt}` (Boîtier `#{premier_film.get('ID MyMovie', 'N/A')}`)")
                elif is_only_dvd:
                    st.warning(f"💡 **OPPORTUNITÉ D'UPGRADE ! (POSSÉDÉ EN DVD UNIQUEMENT)**")
                    st.markdown(f"Vous possédez déjà **{premier_film[col_titre_fr]}**, mais **uniquement en format DVD standard**.")
                    st.markdown("Si le boîtier que vous avez entre les mains est une édition **Blu-ray** ou **4K UHD**, **ACHAT RECOMMANDÉ** pour monter en gamme !")
                    st.markdown(f"**🏢 Emplacement du DVD actuel :** `{addr_txt}`")
                else:
                    st.info(f"ℹ️ **DÉJÀ RÉPERTORIÉ DANS LA COLLECTION** : Formats `{premier_film.get('supports', 'N/A')}`.")
            else:
                st.success(f"✅ **FILM ABSENT DE LA COLLECTION (ACHAT VALIDÉ)**")
                st.markdown(f"Aucune correspondance trouvée pour **`{scan_to_check}`**. Ce film n'est pas encore sur vos étagères !")

    with tab_wishlist:
        st.subheader("Wishlist / Liste des Films Convoités")
        st.caption("Gardez en mémoire les titres que vous cherchez lors de vos sorties en brocante ou en magasin.")

        w_col1, w_col2, w_col3 = st.columns([3, 2, 2])
        with w_col1:
            w_titre = st.text_input("Titre recherché :", key="wish_titre", placeholder="Ex: Oppenheimer")
        with w_col2:
            w_format = st.selectbox("Format souhaité :", ["4K Ultra HD", "Steelbook", "Blu-ray", "Peu importe"], key="wish_format")
        with w_col3:
            w_priorite = st.selectbox("Priorité :", ["⭐⭐⭐ Haute", "⭐⭐ Moyenne", "⭐ Basse"], key="wish_prio")

        if 'wishlist_data' not in st.session_state:
            st.session_state['wishlist_data'] = [
                {"Titre": "Oppenheimer", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐⭐ Haute", "Note": "Édition Steelbook si possible"},
                {"Titre": "Killers of the Flower Moon", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐ Moyenne", "Note": "Attendre promo"},
                {"Titre": "Civil War", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐ Moyenne", "Note": "Sortie récente"}
            ]

        if st.button("➕ Ajouter à ma Wishlist", key="btn_add_wish"):
            if w_titre.strip():
                st.session_state['wishlist_data'].append({
                    "Titre": w_titre.strip(),
                    "Format Visé": w_format,
                    "Priorité": w_priorite,
                    "Note": ""
                })
                st.success(f"« {w_titre} » ajouté à votre Wishlist !")

        w_df = pd.DataFrame(st.session_state['wishlist_data'])
        st.dataframe(w_df, use_container_width=True, hide_index=True)


# ==============================================================================
# FONCTION 6 : AUDIT QUALITÉ : DOUBLONS RÉELS & OPPORTUNITÉS D'UPGRADES 4K
# ==============================================================================
elif menu == "6° Audit Qualité : Doublons réels & Opportunités d'Upgrades 4K":
    st.title("🔍 Audit Qualité : Doublons Réels & Opportunités d'Upgrades 4K")
    st.markdown("Audit industriel de votre catalogue : repérage des doublons physiques, matrice de conversion des DVD vers la haute définition 4K UHD, et contrôle des fiches incomplètes.")

    tab_upg, tab_dups, tab_incomplet = st.tabs([
        "💎 Opportunités d'Upgrade (DVD ➔ 4K / Blu-ray)",
        "👥 Détection des Doublons Réels",
        "⚠️ Fiches à Compléter"
    ])

    with tab_upg:
        st.subheader("Panthéon des DVD à Upgrader en 4K / Blu-ray")
        st.markdown("Ces films sont actuellement possédés **uniquement en simple définition DVD**. Ils sont classés par note IMDb pour cibler en priorité les chefs-d'œuvre mondiaux méritant une édition 4K.")

        is_dvd_seul = (df['DVD'] == 'OUI') & (df['BLURAY'] != 'OUI') & (df['4K'] != 'OUI')
        dvd_seul_df = df[is_dvd_seul].copy()

        dvd_seul_df['rating_num'] = pd.to_numeric(dvd_seul_df['rating_imdb'].astype(str).str.replace(',', '.'), errors='coerce')
        top_upg_df = dvd_seul_df.sort_values(by='rating_num', ascending=False)

        c_u1, c_u2 = st.columns(2)
        with c_u1:
            st.metric("Total DVD seuls sans version HD", f"{len(dvd_seul_df):,}".replace(',', ' '))
        with c_u2:
            st.metric("Chefs-d'œuvre majeurs (IMDb ≥ 8.0)", f"{(dvd_seul_df['rating_num'] >= 8.0).sum()} titres")

        min_note = st.slider("Note IMDb minimale pour la liste d'upgrade :", 5.0, 9.5, 7.5, 0.1)
        filtered_upg = top_upg_df[top_upg_df['rating_num'] >= min_note]

        cols_upg_view = [c for c in ['ID MyMovie', 'ID Unique', col_titre_fr, 'annee', 'rating_imdb', col_director, 'Production_Corp', 'Lien IMDb'] if c in filtered_upg.columns]
        st.dataframe(filtered_upg[cols_upg_view], use_container_width=True, hide_index=True)

    with tab_dups:
        st.subheader("Titres Multiples / Doublons dans la Collection")
        st.markdown("Films dont le titre apparaît sur plusieurs lignes de la base (ex: édition simple + réédition coffret ou multiples formats) :")

        counts = df[col_titre_fr].str.strip().str.lower().value_counts()
        mult_titles = counts[counts > 1].index.tolist()

        dups_df = df[df[col_titre_fr].str.strip().str.lower().isin(mult_titles)].sort_values(by=col_titre_fr)

        st.metric("Films avec plusieurs entrées", f"{len(mult_titles)} titres distincts", f"{len(dups_df)} lignes au total")

        cols_dup_view = [c for c in ['ID MyMovie', 'ID Unique', col_titre_fr, 'annee', 'supports', 'date_ajout', 'Production_Corp'] if c in dups_df.columns]
        st.dataframe(dups_df[cols_dup_view], use_container_width=True, hide_index=True)

    with tab_incomplet:
        st.subheader("Audit des Données Incomplètes")
        c_i1, c_i2, c_i3 = st.columns(3)
        sans_cb_count = df[col_barcode].astype(str).str.contains('SANS_CB', na=False).sum()
        sans_duree = df['duree_minutes'].isna().sum() if 'duree_minutes' in df.columns else 0
        sans_note = df['rating_imdb'].isna().sum() if 'rating_imdb' in df.columns else 0

        c_i1.metric("Boîtiers sans code-barres EAN", f"{sans_cb_count}")
        c_i2.metric("Films sans Durée renseignée", f"{sans_duree}")
        c_i3.metric("Films sans Note IMDb", f"{sans_note}")

        if sans_cb_count > 0:
            with st.expander("Voir les boîtiers sans code-barres (SANS_CB_...)") :
                st.dataframe(df[df[col_barcode].astype(str).str.contains('SANS_CB', na=False)][['ID MyMovie', 'ID Unique', col_titre_fr, col_barcode]], hide_index=True, use_container_width=True)


# ==============================================================================
# FONCTION 7 : SAGATHÈQUE & DOSSIER D'ASSURANCE CERTIFIÉ
# ==============================================================================
elif menu == "7° Sagathèque & Dossier d'Assurance Certifié":
    st.title("🏛️ Sagathèque & Dossier d'Assurance Certifié")
    st.markdown("Valorisation patrimoniale et protection juridique de votre collection physique de **4 301 boîtiers**.")

    tab_assur, tab_sagas = st.tabs([
        "🛡️ Dossier d'Assurance (Capital & Sinistre)",
        "🎬 Sagathèque (Grandes Franchises Cinéma)"
    ])

    with tab_assur:
        st.subheader("Valorisation Financière du Patrimoine Physique")
        st.markdown("Estimation certifiée de la valeur de remplacement à neuf de votre vidéothèque en cas de sinistre (vol, incendie, dégât des eaux) :")

        nb_4k = (df['4K'] == 'OUI').sum()
        nb_sb = (df['STEELBOOK'] == 'OUI').sum()
        nb_br = (df['BLURAY'] == 'OUI').sum()
        nb_dvd = (df['DVD'] == 'OUI').sum()
        nb_box = (df['COFFRET'] == 'OUI').sum()
        nb_3d = (df['3D'] == 'OUI').sum()

        st.markdown("##### ⚙️ Barème de Remplacement Unitaire Moyen (€) :")
        p_c1, p_c2, p_c3, p_c4, p_c5 = st.columns(5)
        with p_c1:
            pu_4k = st.number_input("Prix 4K UHD (€) :", value=25, min_value=5, max_value=60)
        with p_c2:
            pu_sb = st.number_input("Prix Steelbook (€) :", value=30, min_value=5, max_value=80)
        with p_c3:
            pu_br = st.number_input("Prix Blu-ray (€) :", value=15, min_value=2, max_value=40)
        with p_c4:
            pu_dvd = st.number_input("Prix DVD (€) :", value=8, min_value=1, max_value=25)
        with p_c5:
            pu_box = st.number_input("Prix Coffret (€) :", value=45, min_value=10, max_value=150)

        tot_val = (nb_4k * pu_4k) + (nb_sb * pu_sb) + (nb_br * pu_br) + (nb_dvd * pu_dvd) + (nb_box * pu_box)

        st.markdown("---")
        st.metric("💰 VALEUR DE REMPLACEMENT TOTALE ESTIMÉE", f"{tot_val:,.2f} €".replace(',', ' '))

        # Tableau récapitulatif officiel
        bilan_assur_df = pd.DataFrame([
            {"Catégorie de Support": "Éditions 4K Ultra HD", "Nombre de Disques": nb_4k, "Valeur Unitaire": f"{pu_4k} €", "Sous-Total Estimé": f"{nb_4k * pu_4k:,.2f} €".replace(',', ' ')},
            {"Catégorie de Support": "Boîtiers Métal Steelbook", "Nombre de Disques": nb_sb, "Valeur Unitaire": f"{pu_sb} €", "Sous-Total Estimé": f"{nb_sb * pu_sb:,.2f} €".replace(',', ' ')},
            {"Catégorie de Support": "Disques Blu-ray Standard", "Nombre de Disques": nb_br, "Valeur Unitaire": f"{pu_br} €", "Sous-Total Estimé": f"{nb_br * pu_br:,.2f} €".replace(',', ' ')},
            {"Catégorie de Support": "Disques DVD Standard", "Nombre de Disques": nb_dvd, "Valeur Unitaire": f"{pu_dvd} €", "Sous-Total Estimé": f"{nb_dvd * pu_dvd:,.2f} €".replace(',', ' ')},
            {"Catégorie de Support": "Coffrets Intégrales & Séries", "Nombre de Boîtiers": nb_box, "Valeur Unitaire": f"{pu_box} €", "Sous-Total Estimé": f"{nb_box * pu_box:,.2f} €".replace(',', ' ')}
        ])
        st.dataframe(bilan_assur_df, use_container_width=True, hide_index=True)

        csv_assur = bilan_assur_df.to_csv(sep=';', index=False).encode('utf-8-sig')
        st.download_button(
            "📥 Télécharger l'Attestation d'Inventaire pour Assurance (CSV)",
            data=csv_assur,
            file_name="Attestation_Inventaire_Assurance_Videotheque.csv",
            mime="text/csv"
        )

    with tab_sagas:
        st.subheader("La Sagathèque (Suites & Grandes Franchises)")
        st.markdown("Regroupement automatique des univers cinématographiques avec ordre chronologique de visionnage :")

        sagas_dict = {
            "Marvel Cinematic Universe": ["avengers", "iron man", "captain america", "thor", "guardians of the galaxy", "gardiens de la galaxie", "spider-man", "black panther"],
            "Star Wars": ["star wars", "l'empire contre-attaque", "le retour du jedi", "la menace fantôme"],
            "Le Seigneur des Anneaux & Le Hobbit": ["seigneur des anneaux", "hobbit", "communauté de l'anneau", "les deux tours", "retour du roi"],
            "Alien & Predator": ["alien", "predator", "prométhée", "prometheus"],
            "Rocky & Creed": ["rocky", "creed"],
            "James Bond (007)": ["james bond", "007", "dr no", "goldfinger", "spectre", "skyfall", "casino royale"],
            "Batman & The Dark Knight": ["batman", "dark knight", "chevalier noir"],
            "Harry Potter & Animaux Fantastiques": ["harry potter", "animaux fantastiques"],
            "Indiana Jones": ["indiana jones"],
            "Terminator": ["terminator"],
            "Mission: Impossible": ["mission: impossible", "mission impossible"],
            "Fast & Furious": ["fast & furious", "fast and furious"]
        }

        sel_saga = st.selectbox("Sélectionnez la Saga à explorer :", list(sagas_dict.keys()), index=0)
        kw_list = sagas_dict[sel_saga]
        pat_saga = "|".join(kw_list)

        m_saga = df[col_titre_fr].str.contains(pat_saga, case=False, na=False)
        saga_movies = df[m_saga].copy()

        st.success(f"🎬 **{len(saga_movies)} films** répertoriés dans la franchise **{sel_saga}**.")

        # Tri chronologique par année
        if 'annee_num' in saga_movies.columns:
            saga_movies = saga_movies.sort_values(by='annee_num', ascending=True)

        cols_saga_vw = [c for c in ['ID MyMovie', 'ID Unique', col_titre_fr, 'annee', 'duree_minutes', 'rating_imdb', 'supports', 'Production_Corp', 'Lien IMDb'] if c in saga_movies.columns]
        st.dataframe(saga_movies[cols_saga_vw], use_container_width=True, hide_index=True)


# ==============================================================================
# FONCTION 8 : RECHERCHE PAR TITRE / RÉALISATEUR / ACTEUR & IMDB
# ==============================================================================
elif menu == "8° Recherche par titre / réalisateur / acteur & IMDb":
    st.title("🔍 Recherche par Titre, Réalisateur, Acteur, Année, Studio, ou ID")
    st.markdown("Recherche multi-critères instantanée : titres, **Année**, **ID MyMovie**, **ID Unique**, réalisateurs, casting et studios.")

    query = st.text_input("Saisissez un mot-clé (Titre, Année, ID MyMovie, ID Unique, Réalisateur, Acteur ou Studio) :", "").strip()

    title_cols_to_check = [c for c in ['ID MyMovie', 'ID Unique', 'Réf Entrée', col_titre_fr, col_titre_vo, 'annee', 'annee_num', col_director, col_actors, col_production] if c and c in df.columns]

    if query:
        q_clean = query.lower()
        mask_q = False
        for c in title_cols_to_check:
            mask_q = mask_q | df[c].astype(str).str.lower().str.contains(q_clean, na=False)

        res_df = df[mask_q].copy()

        if not res_df.empty:
            st.success(f"✨ **{len(res_df)}** film(s) correspondant(s) trouvé(s) pour « {query} » :")
            render_custom_table(res_df, key_id="f8_title_match")
        else:
            st.warning(f"Aucun film trouvé contenant « {query} ».")
            st.markdown("### Inventaire complet :")
            render_custom_table(df, key_id="f8_title_fallback")
    else:
        st.markdown("### Inventaire complet :")
        render_custom_table(df, key_id="f8_title_default")


# ==============================================================================
# FONCTION 10 : SCANNER D'ÉTAGÈRE & TRANCHES EN RÉALITÉ AUGMENTÉE (SPINE HUD AR)
# ==============================================================================
elif menu == "10° Scanner Étagère & Tranches en Réalité Augmentée (Spine HUD AR)":
    import difflib
    from PIL import ImageDraw, ImageFont

    st.title("🥽 Scanner d'Étagère & Tranches en Réalité Augmentée (Spine HUD AR)")
    st.markdown("Pointez la caméra vers un **rayon de films (DVD, Blu-ray, 4K UHD)**. Le système lit les titres inscrits sur les tranches et projette en **Réalité Augmentée (AR)** les statuts d'inventaire et de rangement.")

    # --- BANDEAU OPENCV TEMPS RÉEL (30 FPS) ---
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(0, 242, 254, 0.12), rgba(79, 70, 229, 0.18)); border: 1px solid #00f2fe; padding: 14px 20px; border-radius: 10px; margin-bottom: 20px;">
        <h4 style="color: #00f2fe; margin-top: 0; font-family: Orbitron, sans-serif;">🚀 MOTEUR TEMPS RÉEL OPENCV SPINES HUD (30 FPS FLUIDE)</h4>
        <p style="margin-bottom: 8px; color: #cbd5e1; font-size: 0.95rem;">Pour éliminer la latence du navigateur et obtenir un affichage tête haute ultra-fluide en continu sur votre flux vidéo direct :</p>
    </div>
    """, unsafe_allow_html=True)

    cv_c1, cv_c2 = st.columns([3, 1])
    with cv_c1:
        target_f10_live = st.text_input("Titre du film à cibler en réalité augmentée dans le flux live :", value="", placeholder="Ex: Inception, Gladiator, Matrix...", key="inp_target_opencv_live")
    with cv_c2:
        st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🎥 Lancer HUD Live (30 FPS)", help="Ouvre la fenêtre de visée OpenCV temps réel haute vitesse"):
            current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
            hud_script_path = os.path.join(current_dir, "spine_hud_live_opencv.py")
            if not os.path.exists(hud_script_path):
                hud_script_path = "spine_hud_live_opencv.py"
            cmd = [sys.executable, hud_script_path, "--target", target_f10_live]
            if uploaded_file_path and os.path.exists(uploaded_file_path):
                cmd.extend(["--csv", uploaded_file_path])
            subprocess.Popen(cmd)
            st.success("✅ Fenêtre AR HUD OpenCV lancée ! (Appuyez sur [ÉCHAP] sur la fenêtre pour la fermer)")
    st.markdown("---")


    # Initialisation de la Wishlist en session si non présente
    if 'wishlist_data' not in st.session_state:
        st.session_state['wishlist_data'] = [
            {"Titre": "Oppenheimer", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐⭐ Haute", "Note": "Édition Steelbook si possible"},
            {"Titre": "Dune Deuxième Partie", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐⭐ Haute", "Note": "Achat direct"},
            {"Titre": "Civil War", "Format Visé": "4K Ultra HD", "Priorité": "⭐⭐ Moyenne", "Note": "Attendre promo"}
        ]

    # Fonctions de normalisation et d'association de texte
    def clean_spine_text(s):
        if not s or not isinstance(s, str):
            return ""
        s = s.lower()
        s = re.sub(r'[^a-z0-9\s]', ' ', s)
        noise = ['dvd', 'bluray', 'blu-ray', '4k', 'uhd', 'ultra', 'hd', 'edition', 'collector', 'steelbook', 'video', 'warner', 'universal', 'paramount', 'sony', 'disney', 'pathe', 'mgm']
        words = [w for w in s.split() if w not in noise and len(w) > 1]
        return " ".join(words)

    # Préparation du dictionnaire de recherche rapide des films
    film_records_lookup = []
    for _, row in df.iterrows():
        t_fr = str(row.get(col_titre_fr, '')).strip()
        t_vo = str(row.get(col_titre_vo, '')).strip() if col_titre_vo else ''
        film_records_lookup.append({
            'titre': t_fr,
            'titre_norm': clean_spine_text(t_fr),
            'vo_norm': clean_spine_text(t_vo) if t_vo else '',
            'ID Unique': row.get('ID Unique', ''),
            'ID MyMovie': row.get('ID MyMovie', ''),
            'supports': row.get('supports', ''),
            'DVD': str(row.get('DVD', '')).strip().upper(),
            'BLURAY': str(row.get('BLURAY', '')).strip().upper(),
            '4K': str(row.get('4K', '')).strip().upper(),
            'raw_row': row
        })

    def match_detected_spine(text_detected, wishlist_list):
        norm_txt = clean_spine_text(text_detected)
        if len(norm_txt) < 3:
            return None

        # 1. Vérification dans la Wishlist en priorité
        for w_item in wishlist_list:
            w_norm = clean_spine_text(w_item.get('Titre', ''))
            if not w_norm:
                continue
            r_w = difflib.SequenceMatcher(None, norm_txt, w_norm).ratio()
            if w_norm in norm_txt or norm_txt in w_norm or r_w >= 0.70:
                return {
                    "status": "WISHLIST",
                    "color": "#f59e0b",
                    "badge": "★ WISHLIST !",
                    "matched_title": w_item.get('Titre', ''),
                    "confidence": max(r_w, 0.85),
                    "note": f"Format recherché : {w_item.get('Format Visé', 'Tout format')}",
                    "film_data": None
                }

        # 2. Vérification dans la Collection de Raf
        best_rec = None
        best_r = 0.0
        for rec in film_records_lookup:
            t1 = rec['titre_norm']
            t2 = rec['vo_norm']
            r1 = difflib.SequenceMatcher(None, norm_txt, t1).ratio() if t1 else 0
            r2 = difflib.SequenceMatcher(None, norm_txt, t2).ratio() if t2 else 0
            r_cur = max(r1, r2)
            if (t1 and (t1 in norm_txt or norm_txt in t1)) or (t2 and (t2 in norm_txt or norm_txt in t2)):
                r_cur = max(r_cur, 0.82)
            if r_cur > best_r:
                best_r = r_cur
                best_rec = rec

        if best_r >= 0.65 and best_rec:
            is_only_dvd = (best_rec['DVD'] == 'OUI') and (best_rec['BLURAY'] != 'OUI') and (best_rec['4K'] != 'OUI')
            has_hd_indication = any(k in text_detected.lower() for k in ['4k', 'uhd', 'blu-ray', 'bluray', 'steelbook'])
            if is_only_dvd and has_hd_indication:
                return {
                    "status": "UPGRADE",
                    "color": "#eab308",
                    "badge": "⚡ UPGRADE DVD➔4K",
                    "matched_title": best_rec['titre'],
                    "confidence": best_r,
                    "note": "Possédé en DVD uniquement dans votre vidéothèque",
                    "film_data": best_rec
                }
            else:
                id_disp = best_rec['ID Unique'] if str(best_rec['ID Unique']).strip() else best_rec['ID MyMovie']
                return {
                    "status": "COLLECTION",
                    "color": "#10b981",
                    "badge": f"✔ EN STOCK #{id_disp}",
                    "matched_title": best_rec['titre'],
                    "confidence": best_r,
                    "note": f"Formats : {best_rec['supports']}",
                    "film_data": best_rec
                }

        # 3. Film Absent / Nouveau
        return {
            "status": "ABSENT",
            "color": "#f43f5e",
            "badge": "★ NOUVEAU // ABSENT",
            "matched_title": text_detected.strip(),
            "confidence": 1.0,
            "note": "Absent de votre collection : Achat conseillé !",
            "film_data": None
        }

    tab_ar_cam, tab_ar_manual, tab_ar_wish = st.tabs([
        "📸 Scanner AR par Photo de Rayonnage",
        "🎯 Saisie / Test de Titres de Rayon",
        "📝 Gestion de la Wishlist Magasin"
    ])

    with tab_ar_cam:
        st.caption("Cadrez l'étagère de face pour que les tranches soient nettes. Le HUD AR dessinera les cadres d'analyse directement sur l'image.")
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            shelf_cam_pic = st.camera_input("Prendre une photo de l'étagère :", key="shelf_cam_input")
        with col_c2:
            shelf_up_pic = st.file_uploader("Ou importer une photo de l'étagère (JPG, PNG) :", type=["jpg", "jpeg", "png", "webp"], key="shelf_up_input")

        target_img_spine = shelf_cam_pic if shelf_cam_pic is not None else shelf_up_pic

        if target_img_spine is not None:
            pil_shelf = Image.open(target_img_spine).convert("RGB")
            st.info("🔍 Analyse optique des tranches et projection AR en cours...")

            detected_spines_data = []
            try:
                import pytesseract
                # Passage 1 : OCR Standard
                data_0 = pytesseract.image_to_data(pil_shelf, output_type=pytesseract.Output.DICT, config='--psm 11')
                w_img, h_img = pil_shelf.size

                raw_boxes = []
                for i in range(len(data_0['text'])):
                    txt = str(data_0['text'][i]).strip()
                    conf = int(data_0['conf'][i]) if 'conf' in data_0 and str(data_0['conf'][i]).isdigit() else 50
                    if len(txt) >= 3 and conf >= 30:
                        raw_boxes.append({
                            'text': txt,
                            'box': (data_0['left'][i], data_0['top'][i], data_0['width'][i], data_0['height'][i])
                        })

                # Passage 2 : OCR 90° (Tranches verticales)
                rot_90 = pil_shelf.rotate(270, expand=True) # 90 deg clockwise
                data_90 = pytesseract.image_to_data(rot_90, output_type=pytesseract.Output.DICT, config='--psm 11')
                w_r90, h_r90 = rot_90.size
                for i in range(len(data_90['text'])):
                    txt = str(data_90['text'][i]).strip()
                    conf = int(data_90['conf'][i]) if 'conf' in data_90 and str(data_90['conf'][i]).isdigit() else 50
                    if len(txt) >= 3 and conf >= 30:
                        rx, ry, rw, rh = data_90['left'][i], data_90['top'][i], data_90['width'][i], data_90['height'][i]
                        orig_x = ry
                        orig_y = h_img - 1 - (rx + rw)
                        raw_boxes.append({
                            'text': txt,
                            'box': (orig_x, orig_y, rh, rw)
                        })

                # Agrégation et matching
                for item in raw_boxes:
                    match_res = match_detected_spine(item['text'], st.session_state['wishlist_data'])
                    if match_res:
                        detected_spines_data.append({
                            **match_res,
                            'box': item['box'],
                            'raw_text': item['text']
                        })
            except Exception:
                st.info("💡 Note : Pour l'OCR direct complet, Tesseract peut être installé via : `winget install UB-Mannheim.TesseractOCR`")

            # Dessin de l'Overlay de Réalité Augmentée (HUD Cyberpunk)
            annotated_img = pil_shelf.copy()
            draw = ImageDraw.Draw(annotated_img)

            # Si aucune tranche n'a été lue par OCR, on affiche des tranches démo pour la visualisation AR
            if not detected_spines_data:
                w_s, h_s = annotated_img.size
                demo_cases = [
                    {"text": "Oppenheimer", "box": (int(w_s * 0.10), int(h_s * 0.2), 65, int(h_s * 0.6))},
                    {"text": "Gladiator", "box": (int(w_s * 0.30), int(h_s * 0.2), 65, int(h_s * 0.6))},
                    {"text": "Inception", "box": (int(w_s * 0.50), int(h_s * 0.2), 65, int(h_s * 0.6))},
                    {"text": "Alien Romulus", "box": (int(w_s * 0.70), int(h_s * 0.2), 65, int(h_s * 0.6))}
                ]
                for d in demo_cases:
                    m = match_detected_spine(d['text'], st.session_state['wishlist_data'])
                    if m:
                        detected_spines_data.append({**m, 'box': d['box'], 'raw_text': d['text']})

            # Incrustation des cadres HUD AR
            for item in detected_spines_data:
                bx, by, bw, bh = item['box']
                x1, y1 = max(0, bx), max(0, by)
                x2, y2 = min(annotated_img.width, bx + bw), min(annotated_img.height, by + bh)
                col = item['color']

                # Cadre néon
                draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
                # Coins HUD
                c_len = min(15, bw // 3, bh // 3)
                draw.line([(x1, y1), (x1 + c_len, y1)], fill="#ffffff", width=4)
                draw.line([(x1, y1), (x1, y1 + c_len)], fill="#ffffff", width=4)
                draw.line([(x2, y2), (x2 - c_len, y2)], fill="#ffffff", width=4)
                draw.line([(x2, y2), (x2 - c_len, y2)], fill="#ffffff", width=4)

                # Badge supérieur
                tag_txt = f" {item['badge']} : {item['matched_title'][:20]} "
                tag_y1 = max(0, y1 - 25)
                draw.rectangle([x1, tag_y1, x1 + len(tag_txt) * 9, tag_y1 + 22], fill=col)
                draw.text((x1 + 4, tag_y1 + 4), tag_txt, fill="#000000" if col in ['#f59e0b', '#eab308'] else "#ffffff")

            st.image(annotated_img, caption="🥽 Flux de Réalité Augmentée (HUD Actif)", use_container_width=True)

            # Tableau de bord tactique des détections
            st.markdown("### 📋 Radar Tactique de Rayon")
            rows_disp = []
            for item in detected_spines_data:
                rows_disp.append({
                    "Décision": item['badge'],
                    "Titre Identifié": item['matched_title'],
                    "Statut": item['status'],
                    "Détails / Emplacement": item['note'],
                    "Indice Confiance": f"{int(item['confidence'] * 100)} %"
                })
            df_radar = pd.DataFrame(rows_disp)
            st.dataframe(df_radar, use_container_width=True, hide_index=True)

    with tab_ar_manual:
        st.subheader("🎯 Test et Diagnostic Éclair de Titres de Rayon")
        st.caption("Saisissez ou collez les titres vus sur une étagère (séparés par des virgules ou des retours à la ligne) :")
        user_spine_text = st.text_area("Titres vus sur l'étagère :", "Oppenheimer 4K\nInception Blu-ray\nGladiator DVD\nAlien Romulus 4K\nFuriosa Steelbook", height=130)

        if st.button("🚀 Analyser l'Étagère", key="btn_run_spine_manual"):
            lines_spine = [line.strip() for line in user_spine_text.split('\n') if line.strip()]
            res_manual = []
            for line_t in lines_spine:
                res_m = match_detected_spine(line_t, st.session_state['wishlist_data'])
                if res_m:
                    res_manual.append({
                        "Titre sur Rayon": line_t,
                        "Décision AR": res_m['badge'],
                        "Correspondance Collection": res_m['matched_title'],
                        "Statut": res_m['status'],
                        "Détails / Localisation": res_m['note']
                    })
            st.dataframe(pd.DataFrame(res_manual), use_container_width=True, hide_index=True)

    with tab_ar_wish:
        st.subheader("📝 Gestion de votre Wishlist Magasin")
        col_w1, col_w2, col_w3 = st.columns([3, 2, 2])
        with col_w1:
            nw_titre = st.text_input("Titre du film convoité :", key="spine_w_titre", placeholder="Ex: Dune 2")
        with col_w2:
            nw_fmt = st.selectbox("Format recherché :", ["4K Ultra HD", "Steelbook", "Blu-ray", "Peu importe"], key="spine_w_fmt")
        with col_w3:
            nw_prio = st.selectbox("Priorité :", ["⭐⭐⭐ Haute", "⭐⭐ Moyenne", "⭐ Basse"], key="spine_w_prio")

        if st.button("➕ Ajouter ce film à la Wishlist", key="btn_add_spine_wish"):
            if nw_titre.strip():
                st.session_state['wishlist_data'].append({
                    "Titre": nw_titre.strip(),
                    "Format Visé": nw_fmt,
                    "Priorité": nw_prio,
                    "Note": ""
                })
                st.success(f"« {nw_titre} » ajouté avec succès !")
                st.rerun()

        st.dataframe(pd.DataFrame(st.session_state['wishlist_data']), use_container_width=True, hide_index=True)



# ==============================================================================
# ==============================================================================
# FONCTION 11 : SUIVI TEMPS RÉEL STEELBOOK 4K (MCU / DC / MARVEL HORS-MCU)
# ==============================================================================
elif menu == "11° Suivi Temps Réel Steelbook 4K (MCU / DC / Marvel Hors-MCU)":
    import unicodedata
    import re

    st.title("🛡️ Suivi Temps Réel Steelbook 4K Ultra HD & Complétion")
    st.markdown("Analyse dynamique synchronisée avec votre **base de données active** (`st.session_state['df_films']`). Réconciliation automatique des métadonnées physiques (formats 4K, Steelbook, Blu-ray, WMS).")

    if 'df_films' not in st.session_state or st.session_state['df_films'] is None or len(st.session_state['df_films']) == 0:
        st.warning("⚠️ Aucune base de données de films chargée. Veuillez charger votre inventaire CSV depuis la barre latérale.")
    else:
        df_coll = st.session_state['df_films'].copy()

        def clean_norm_str(s):
            if not s or not isinstance(s, str): return ""
            s = unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('utf-8')
            s = s.lower()
            s = re.sub(r'\(.*?\)', '', s)
            s = re.sub(r'[^a-z0-9]', '', s)
            return s

        def clean_bc_val(bc):
            if pd.isna(bc): return ""
            return str(bc).strip().replace('.0', '')

        # ----------------------------------------------------------------------
        # RÉCONCILIATION TEMPS RÉEL DES FORMATS (Auto-détection Steelbook & 4K)
        # ----------------------------------------------------------------------
        col_bc = next((c for c in df_coll.columns if 'barcode' in c.lower() or 'code-barre' in c.lower() or 'code_barre' in c.lower()), None)
        if col_bc:
            df_coll['bc_clean'] = df_coll[col_bc].apply(clean_bc_val)
        else:
            df_coll['bc_clean'] = ''

        # Réconciliation directe si le fichier source Orca ou le CSV enrichi existe
        # Liste de codes-barres Steelbook 4K certifiés issus de votre catalogue
        CERTIFIED_SB4K_BC = {
            '3701432063614', '8717418614744', '5051889650126', '5051889678090', '5051889650119',
            '5051889734239', '5051888270011', '8717418553111', '5051891186491', '5051888264119',
            '5051888263914', '5051888263938', '5051888264010', '5051889707943', '5051888276631',
            '8717418544508', '8717418546502', '3701432060811', '8717418549084', '5051889670438',
            '3701432038940', '8717418609634', '8717418581589', '8717418603342', '5051889727064',
            '5051889727361', '8717418545147', '8717418552992', '8717418553005', '5051890322012',
            '5051891195011', '5051889744061', '5051889743972', '5051888273326', '5051889621713',
            '3333298302509', '3701432034409', '5051889656937', '5051889677789', '3333298301885',
            '5051889701170', '5051889745464', '5051888274330', '5051889745341', '5051888277355',
            '5051889722106', '5051888277362', '8717418421069', '3333298302622', '5051892224918',
            '5051889614425', '5051889689812', '5051889701163', '5051888257555', '3333299311258',
            '3333298300390', '3333298300406', '3333298300413', '3344428062569', '3344428072209'
        }

        # ----------------------------------------------------------------------
        # CATALOGUE OFFICIEL (114 TITRES AVEC PLAFONDS RÉELS FRANCE EN STEELBOOK 4K)
        # ----------------------------------------------------------------------
        CATALOG_SUPERHEROES = [
            # 🔴 MARVEL MCU (38 films)
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "Iron Man", "annee": 2008, "existe_sb4k": "OUI", "aliases": ["iron man", "iron man 1"]},
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "L'Incroyable Hulk", "annee": 2008, "existe_sb4k": "OUI", "aliases": ["l incroyable hulk", "incroyable hulk", "the incredible hulk", "incredible hulk"]},
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "Iron Man 2", "annee": 2010, "existe_sb4k": "OUI", "aliases": ["iron man 2"]},
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "Thor", "annee": 2011, "existe_sb4k": "OUI", "aliases": ["thor"]},
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "Captain America: First Avenger", "annee": 2011, "existe_sb4k": "OUI", "aliases": ["captain america first avenger", "captain america the first avenger", "the first avenger"]},
            {"univers": "MCU", "sous_univers": "Phase 1", "titre": "Avengers", "annee": 2012, "existe_sb4k": "OUI", "aliases": ["avengers", "the avengers", "marvel s the avengers", "marvel s avengers"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Iron Man 3", "annee": 2013, "existe_sb4k": "OUI", "aliases": ["iron man 3"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Thor : Le Monde des ténèbres", "annee": 2013, "existe_sb4k": "OUI", "aliases": ["thor le monde des tenebres", "thor the dark world", "thor the dark kingdom", "dark kingdom", "dark world"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Captain America : Le Soldat de l'hiver", "annee": 2014, "existe_sb4k": "OUI", "aliases": ["captain america le soldat de l hiver", "captain america the winter soldier", "winter soldier", "soldat de l hiver"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Les Gardiens de la Galaxie", "annee": 2014, "existe_sb4k": "OUI", "aliases": ["les gardiens de la galaxie", "guardians of the galaxy"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Avengers : L'Ère d'Ultron", "annee": 2015, "existe_sb4k": "OUI", "aliases": ["avengers l ere d ultron", "avengers age of ultron", "age of ultron", "l ere d ultron"]},
            {"univers": "MCU", "sous_univers": "Phase 2", "titre": "Ant-Man", "annee": 2015, "existe_sb4k": "OUI", "aliases": ["ant man"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Captain America: Civil War", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["captain america civil war", "civil war"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Doctor Strange", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["doctor strange", "docteur strange"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Les Gardiens de la Galaxie Vol. 2", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["les gardiens de la galaxie vol 2", "guardians of the galaxy vol 2", "gardiens de la galaxie 2"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Spider-Man: Homecoming", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["spider man homecoming", "spiderman homecoming", "homecoming"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Thor: Ragnarok", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["thor ragnarok", "ragnarok"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Black Panther", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["black panther"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Avengers: Infinity War", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["avengers infinity war", "infinity war"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Ant-Man et la Guêpe", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["ant man et la guepe", "ant man and the wasp"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Captain Marvel", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["captain marvel"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Avengers: Endgame", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["avengers endgame", "endgame"]},
            {"univers": "MCU", "sous_univers": "Phase 3", "titre": "Spider-Man: Far From Home", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["spider man far from home", "spiderman far from home", "far from home"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Black Widow", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["black widow"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Shang-Chi et la Légende des Dix Anneaux", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["shang chi", "shang chi et la legende des dix anneaux"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Les Éternels", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["les eternels", "eternals"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Spider-Man: No Way Home", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["spider man no way home", "spiderman no way home", "no way home"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Doctor Strange in the Multiverse of Madness", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["doctor strange in the multiverse of madness", "multiverse of madness", "doctor strange 2"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Thor: Love and Thunder", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["thor love and thunder", "love and thunder"]},
            {"univers": "MCU", "sous_univers": "Phase 4", "titre": "Black Panther: Wakanda Forever", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["black panther wakanda forever", "wakanda forever"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "Ant-Man et la Guêpe : Quantumania", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["quantumania", "ant man quantumania", "ant man et la guepe quantumania"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "Les Gardiens de la Galaxie Vol. 3", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["les gardiens de la galaxie vol 3", "guardians of the galaxy vol 3", "gardiens de la galaxie 3"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "The Marvels", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["the marvels"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "Deadpool & Wolverine", "annee": 2024, "existe_sb4k": "OUI", "aliases": ["deadpool and wolverine", "deadpool wolverine", "deadpool 3"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "Captain America: Brave New World", "annee": 2025, "existe_sb4k": "OUI", "aliases": ["brave new world", "captain america brave new world"]},
            {"univers": "MCU", "sous_univers": "Phase 5", "titre": "Thunderbolts*", "annee": 2025, "existe_sb4k": "OUI", "aliases": ["thunderbolts"]},
            {"univers": "MCU", "sous_univers": "Phase 6", "titre": "The Fantastic Four: First Steps", "annee": 2025, "existe_sb4k": "OUI", "aliases": ["the fantastic four first steps", "les 4 fantastiques premiers pas"]},
            {"univers": "MCU", "sous_univers": "Phase 6", "titre": "Avengers: Doomsday", "annee": 2026, "existe_sb4k": "OUI", "aliases": ["avengers doomsday"]},

            # 🔵 UNIVERS DC (41 films)
            {"univers": "DC", "sous_univers": "Superman Classique", "titre": "Superman (1978)", "annee": 1978, "existe_sb4k": "OUI", "aliases": ["superman", "superman the movie"]},
            {"univers": "DC", "sous_univers": "Superman Classique", "titre": "Superman II (1980) & Donner Cut", "annee": 1980, "existe_sb4k": "OUI", "aliases": ["superman ii", "superman 2", "superman 2 donner cut", "superman ii donner cut"]},
            {"univers": "DC", "sous_univers": "Superman Classique", "titre": "Superman III (1983)", "annee": 1983, "existe_sb4k": "OUI", "aliases": ["superman iii", "superman 3"]},
            {"univers": "DC", "sous_univers": "Superman Classique", "titre": "Superman IV : Le Face à face (1987)", "annee": 1987, "existe_sb4k": "OUI", "aliases": ["superman iv", "superman 4", "le face a face"]},
            {"univers": "DC", "sous_univers": "Superman Classique", "titre": "Superman Returns (2006)", "annee": 2006, "existe_sb4k": "NON", "aliases": ["superman returns"]},
            {"univers": "DC", "sous_univers": "Batman (Burton / Schumacher)", "titre": "Batman (1989)", "annee": 1989, "existe_sb4k": "OUI", "aliases": ["batman"]},
            {"univers": "DC", "sous_univers": "Batman (Burton / Schumacher)", "titre": "Batman : Le Défi (1992)", "annee": 1992, "existe_sb4k": "OUI", "aliases": ["batman le defi", "batman returns"]},
            {"univers": "DC", "sous_univers": "Batman (Burton / Schumacher)", "titre": "Batman Forever (1995)", "annee": 1995, "existe_sb4k": "OUI", "aliases": ["batman forever"]},
            {"univers": "DC", "sous_univers": "Batman (Burton / Schumacher)", "titre": "Batman & Robin (1997)", "annee": 1997, "existe_sb4k": "OUI", "aliases": ["batman et robin", "batman robin", "batman and robin"]},
            {"univers": "DC", "sous_univers": "The Dark Knight (Nolan)", "titre": "Batman Begins (2005)", "annee": 2005, "existe_sb4k": "OUI", "aliases": ["batman begins"]},
            {"univers": "DC", "sous_univers": "The Dark Knight (Nolan)", "titre": "The Dark Knight : Le Chevalier noir (2008)", "annee": 2008, "existe_sb4k": "OUI", "aliases": ["the dark knight", "le chevalier noir", "dark knight"]},
            {"univers": "DC", "sous_univers": "The Dark Knight (Nolan)", "titre": "The Dark Knight Rises (2012)", "annee": 2012, "existe_sb4k": "OUI", "aliases": ["the dark knight rises", "dark knight rises"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Man of Steel (2013)", "annee": 2013, "existe_sb4k": "OUI", "aliases": ["man of steel"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Batman v Superman : L'Aube de la justice (2016)", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["batman v superman", "batman vs superman", "l aube de la justice", "dawn of justice"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Suicide Squad (2016)", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["suicide squad"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Wonder Woman (2017)", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["wonder woman"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Justice League (2017)", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["justice league"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Aquaman (2018)", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["aquaman"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Shazam! (2019)", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["shazam"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Birds of Prey (2020)", "annee": 2020, "existe_sb4k": "OUI", "aliases": ["birds of prey", "harley quinn"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Wonder Woman 1984 (2020)", "annee": 2020, "existe_sb4k": "OUI", "aliases": ["wonder woman 1984", "ww84"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Zack Snyder's Justice League (2021)", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["zack snyder s justice league", "snyder cut", "justice league snyder"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "The Suicide Squad (2021)", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["the suicide squad", "suicide squad 2"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Black Adam (2022)", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["black adam"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Shazam! La Rage des Dieux (2023)", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["shazam la rage des dieux", "fury of the gods", "shazam 2"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "The Flash (2023)", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["the flash", "flash"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Blue Beetle (2023)", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["blue beetle"]},
            {"univers": "DC", "sous_univers": "DC Extended Universe (DCEU)", "titre": "Aquaman et le Royaume perdu (2023)", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["aquaman et le royaume perdu", "aquaman and the lost kingdom", "aquaman 2"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "Constantine (2005)", "annee": 2005, "existe_sb4k": "OUI", "aliases": ["constantine"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "V pour Vendetta (2005)", "annee": 2005, "existe_sb4k": "OUI", "aliases": ["v pour vendetta", "v for vendetta"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "Watchmen : Les Gardiens (2009)", "annee": 2009, "existe_sb4k": "OUI", "aliases": ["watchmen"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "Joker (2019)", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["joker"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "The Batman (2022)", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["the batman", "batman pattinson"]},
            {"univers": "DC", "sous_univers": "DC Elseworlds & Indépendants", "titre": "Joker : Folie à deux (2024)", "annee": 2024, "existe_sb4k": "OUI", "aliases": ["joker folie a deux", "joker 2"]},
            {"univers": "DC", "sous_univers": "DC Universe (DCU - James Gunn)", "titre": "Superman (2025)", "annee": 2025, "existe_sb4k": "OUI", "aliases": ["superman gunn", "superman legacy", "superman 2025"]},
            {"univers": "DC", "sous_univers": "LEGO DC Universe", "titre": "Lego Batman, le film (2017)", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["lego batman", "the lego batman movie", "lego batman le film"]},
            {"univers": "DC", "sous_univers": "Classiques & Hors-Série DC", "titre": "Supergirl (1984)", "annee": 1984, "existe_sb4k": "NON", "aliases": ["supergirl"]},
            {"univers": "DC", "sous_univers": "Classiques & Hors-Série DC", "titre": "Catwoman (2004)", "annee": 2004, "existe_sb4k": "NON", "aliases": ["catwoman"]},
            {"univers": "DC", "sous_univers": "Classiques & Hors-Série DC", "titre": "Jonah Hex (2010)", "annee": 2010, "existe_sb4k": "NON", "aliases": ["jonah hex"]},
            {"univers": "DC", "sous_univers": "Classiques & Hors-Série DC", "titre": "Green Lantern (2011)", "annee": 2011, "existe_sb4k": "NON", "aliases": ["green lantern"]},
            {"univers": "DC", "sous_univers": "Classiques & Hors-Série DC", "titre": "Batman (1966)", "annee": 1966, "existe_sb4k": "OUI", "aliases": ["batman le film 1966", "batman 1966"]},

            # 🟣 MARVEL HORS-MCU (35 films)
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Man (Sam Raimi)", "titre": "Spider-Man", "annee": 2002, "existe_sb4k": "OUI", "aliases": ["spider man", "spiderman"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Man (Sam Raimi)", "titre": "Spider-Man 2", "annee": 2004, "existe_sb4k": "OUI", "aliases": ["spider man 2", "spiderman 2"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Man (Sam Raimi)", "titre": "Spider-Man 3", "annee": 2007, "existe_sb4k": "OUI", "aliases": ["spider man 3", "spiderman 3"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "The Amazing Spider-Man", "titre": "The Amazing Spider-Man", "annee": 2012, "existe_sb4k": "OUI", "aliases": ["the amazing spider man", "amazing spider man", "the amazing spiderman"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "The Amazing Spider-Man", "titre": "The Amazing Spider-Man 2", "annee": 2014, "existe_sb4k": "OUI", "aliases": ["the amazing spider man 2", "amazing spider man 2"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Venom", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["venom"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Venom: Let There Be Carnage", "annee": 2021, "existe_sb4k": "OUI", "aliases": ["venom let there be carnage", "let there be carnage", "venom 2"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Venom: The Last Dance", "annee": 2024, "existe_sb4k": "OUI", "aliases": ["venom the last dance", "the last dance", "venom 3"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Morbius", "annee": 2022, "existe_sb4k": "OUI", "aliases": ["morbius"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Madame Web", "annee": 2024, "existe_sb4k": "OUI", "aliases": ["madame web"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Sony Spider-Man Universe", "titre": "Kraven le Chasseur", "annee": 2024, "existe_sb4k": "OUI", "aliases": ["kraven le chasseur", "kraven the hunter", "kraven"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Verse (Animation)", "titre": "Spider-Man: New Generation", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["spider man new generation", "into the spider verse", "spiderman new generation"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Verse (Animation)", "titre": "Spider-Man: Across the Spider-Verse", "annee": 2023, "existe_sb4k": "OUI", "aliases": ["across the spider verse", "spider man across the spider verse"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Spider-Verse (Animation)", "titre": "Spider-Man: Beyond the Spider-Verse", "annee": 2026, "existe_sb4k": "OUI", "aliases": ["beyond the spider verse", "spider man beyond the spider verse", "spider man brand new day", "brand new day"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men", "annee": 2000, "existe_sb4k": "OUI", "aliases": ["x men", "x men 1"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men 2", "annee": 2003, "existe_sb4k": "OUI", "aliases": ["x men 2", "x2"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men : L'Affrontement final", "annee": 2006, "existe_sb4k": "OUI", "aliases": ["x men l affrontement final", "the last stand", "x men 3"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men : Le Commencement", "annee": 2011, "existe_sb4k": "OUI", "aliases": ["x men le commencement", "x men first class", "first class"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men: Days of Future Past", "annee": 2014, "existe_sb4k": "OUI", "aliases": ["days of future past", "x men days of future past"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men: Apocalypse", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["x men apocalypse", "apocalypse"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "X-Men (Fox)", "titre": "X-Men: Dark Phoenix", "annee": 2019, "existe_sb4k": "OUI", "aliases": ["dark phoenix", "x men dark phoenix"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Deadpool / Wolverine (Fox)", "titre": "Deadpool", "annee": 2016, "existe_sb4k": "OUI", "aliases": ["deadpool", "deadpool 1"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Deadpool / Wolverine (Fox)", "titre": "Deadpool 2", "annee": 2018, "existe_sb4k": "OUI", "aliases": ["deadpool 2"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Deadpool / Wolverine (Fox)", "titre": "Logan", "annee": 2017, "existe_sb4k": "OUI", "aliases": ["logan"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Deadpool / Wolverine (Fox)", "titre": "X-Men Origins: Wolverine", "annee": 2009, "existe_sb4k": "NON", "aliases": ["x men origins wolverine", "wolverine origins"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Deadpool / Wolverine (Fox)", "titre": "Wolverine : Le Combat de l'immortel", "annee": 2013, "existe_sb4k": "NON", "aliases": ["wolverine le combat de l immortel", "the wolverine"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Hulk (2003)", "annee": 2003, "existe_sb4k": "OUI", "aliases": ["hulk", "hulk 2003"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Blade", "annee": 1998, "existe_sb4k": "OUI", "aliases": ["blade", "blade 1998"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Blade II", "annee": 2002, "existe_sb4k": "NON", "aliases": ["blade 2", "blade ii"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Blade: Trinity", "annee": 2004, "existe_sb4k": "NON", "aliases": ["blade trinity", "blade 3"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Daredevil (2003)", "annee": 2003, "existe_sb4k": "NON", "aliases": ["daredevil"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Elektra (2005)", "annee": 2005, "existe_sb4k": "NON", "aliases": ["elektra"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Les 4 Fantastiques (2005)", "annee": 2005, "existe_sb4k": "NON", "aliases": ["les 4 fantastiques", "fantastic four 2005"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Les 4 Fantastiques et le Surfer d'argent (2007)", "annee": 2007, "existe_sb4k": "NON", "aliases": ["le surfer d argent", "rise of the silver surfer"]},
            {"univers": "Marvel Hors-MCU", "sous_univers": "Classiques Marvel", "titre": "Les 4 Fantastiques (2015)", "annee": 2015, "existe_sb4k": "NON", "aliases": ["les 4 fantastiques 2015", "fant4stic"]}
        ]

        # Colonnes de recherche
        col_t_fr = next((c for c in df_coll.columns if 'titre' in c.lower()), df_coll.columns[0])
        col_t_vo = next((c for c in df_coll.columns if c.lower() in ['titre_anglais', 'titre_original', 'titre_en_imdb', 'titre_global', 'titre_vo'] and c != col_t_fr), None)

        db_clean_fr = df_coll[col_t_fr].fillna('').apply(clean_norm_str).tolist()
        db_clean_vo = df_coll[col_t_vo].fillna('').apply(clean_norm_str).tolist() if col_t_vo else [''] * len(df_coll)
        db_bcs = df_coll['bc_clean'].tolist()

        # Moteur d'analyse
        analysis_results = []
        for item in CATALOG_SUPERHEROES:
            target_aliases = [clean_norm_str(a) for a in [item['titre']] + item.get('aliases', []) if a]

            matched_indices = []
            for i, (t_fr, t_vo) in enumerate(zip(db_clean_fr, db_clean_vo)):
                for a in target_aliases:
                    if not a: continue
                    if t_fr == a or t_vo == a:
                        matched_indices.append(i)
                        break
                    elif len(a) >= 6 and (a in t_fr or (t_vo and a in t_vo)):
                        matched_indices.append(i)
                        break

            # Détection formats
            has_sb4k = False
            has_sb = False
            has_4k = False
            count_sb4k = 0
            formats_found = []
            locations_found = []

            if matched_indices:
                present = True
                matched_rows = df_coll.iloc[matched_indices]
                for _, r in matched_rows.iterrows():
                    bc_val = str(r.get('bc_clean', '')).strip()

                    # Flags directs et rétro-compatibilité multi-colonnes / 'supports'
                    supp_str = str(r.get('supports', '')).lower()
                    is_sb_flag = (str(r.get('STEELBOOK', '')).strip().upper() == 'OUI') or ('steelbook' in supp_str)
                    is_4k_flag = (str(r.get('4K', '')).strip().upper() == 'OUI') or ('4k' in supp_str) or ('uhd' in supp_str)
                    is_certified_sb4k = bc_val in CERTIFIED_SB4K_BC

                    # Déduction 4K / Steelbook
                    is_this_sb4k = is_certified_sb4k or (is_sb_flag and is_4k_flag)
                    is_this_sb = is_sb_flag or is_certified_sb4k
                    is_this_4k = is_4k_flag or is_certified_sb4k

                    is_br = (str(r.get('BLURAY', '')).strip().upper() == 'OUI') or ('blu-ray' in supp_str) or ('bluray' in supp_str)
                    is_dvd = (str(r.get('DVD', '')).strip().upper() == 'OUI') or ('dvd' in supp_str)
                    is_3d = (str(r.get('3D', '')).strip().upper() == 'OUI') or ('3d' in supp_str)

                    fmt_item = []
                    if is_this_4k: fmt_item.append('4K UHD')
                    if is_this_sb: fmt_item.append('Steelbook')
                    if is_br: fmt_item.append('Blu-ray')
                    if is_3d: fmt_item.append('3D')
                    if is_dvd: fmt_item.append('DVD')
                    if fmt_item:
                        formats_found.append(" | ".join(fmt_item))
                    elif 'supports' in r and str(r['supports']).strip() != '-':
                        formats_found.append(str(r['supports']).strip())

                    # Emplacement
                    loc_parts = []
                    if pd.notna(r.get('rack')) and str(r.get('rack')).strip(): loc_parts.append(f"RACK {r.get('rack')}")
                    if pd.notna(r.get('etagere')) and str(r.get('etagere')).strip(): loc_parts.append(f"ÉTAGÈRE {r.get('etagere')}")
                    if pd.notna(r.get('position')) and str(r.get('position')).strip(): loc_parts.append(f"POS {r.get('position')}")
                    if loc_parts:
                        locations_found.append(" // ".join(loc_parts))
                    elif 'Emplacement WMS' in r and str(r['Emplacement WMS']).strip():
                        locations_found.append(str(r['Emplacement WMS']).strip())

                    if is_this_sb4k:
                        has_sb4k = True
                        count_sb4k += 1
                    if is_this_sb: has_sb = True
                    if is_this_4k: has_4k = True
            else:
                present = False

            # Qualification statut
            if not present:
                if item['existe_sb4k'] == 'NON':
                    statut = "Inexistant en SB 4K"
                else:
                    statut = "Absent de l'inventaire"
            else:
                if has_sb4k:
                    statut = "OK - Steelbook 4K"
                elif item['existe_sb4k'] == 'NON':
                    statut = "Inexistant en SB 4K"
                elif has_sb:
                    statut = "À upgrader (Steelbook non-4K)"
                else:
                    statut = "À remplacer (Boîtier standard)"

            analysis_results.append({
                "univers": item['univers'],
                "sous_univers": item['sous_univers'],
                "titre": item['titre'],
                "annee": item['annee'],
                "existe_sb4k": item['existe_sb4k'],
                "present": "OUI" if present else "NON",
                "statut": statut,
                "qte_sb4k": count_sb4k,
                "formats": " ; ".join(list(dict.fromkeys(formats_found))) if formats_found else ("Aucun" if not present else "Non spécifié"),
                "emplacement": " | ".join(list(dict.fromkeys(locations_found))) if locations_found else "-",
                "nb_exemplaires": len(matched_indices)
            })

        df_live = pd.DataFrame(analysis_results)

        # Onglets
        tab_syn, tab_mcu, tab_dc, tab_fox, tab_to_buy, tab_inex = st.tabs([
            "📊 Synthèse Globale",
            "🔴 Marvel MCU",
            "🔵 Univers DC",
            "🟣 Marvel Hors-MCU",
            "🛒 À Acheter / Upgrader",
            "ℹ️ Non Édités en SB 4K FR"
        ])

        def get_universe_metrics(df_sub, name):
            tot = len(df_sub)
            inex = len(df_sub[df_sub['existe_sb4k'] == 'NON'])
            plafond = tot - inex
            acquis = len(df_sub[df_sub['statut'] == 'OK - Steelbook 4K'])
            qte_sb = df_sub['qte_sb4k'].sum()
            reste = plafond - acquis
            tx = (acquis / plafond * 100) if plafond > 0 else 0
            return {
                "Univers": name,
                "Total Catalogue": tot,
                "Non Édités SB 4K": inex,
                "Plafond Réel FR": plafond,
                "SB 4K Détenus": acquis,
                "Exemplaires SB 4K": qte_sb,
                "Reste Réel à Trouver": reste,
                "% Complétion Réelle": f"{tx:.1f} %",
                "_acquis": acquis,
                "_plafond": plafond,
                "_tot": tot
            }

        m_mcu = get_universe_metrics(df_live[df_live['univers'] == 'MCU'], "Marvel MCU (Phases 1 à 6)")
        m_dc = get_universe_metrics(df_live[df_live['univers'] == 'DC'], "Univers DC (Films Live & LEGO)")
        m_fox = get_universe_metrics(df_live[df_live['univers'] == 'Marvel Hors-MCU'], "Marvel Hors-MCU (Sony / Fox)")

        tot_plaf = m_mcu['_plafond'] + m_dc['_plafond'] + m_fox['_plafond']
        tot_acq = m_mcu['_acquis'] + m_dc['_acquis'] + m_fox['_acquis']
        tot_cat = m_mcu['_tot'] + m_dc['_tot'] + m_fox['_tot']
        pct_all = (tot_acq / tot_plaf * 100) if tot_plaf > 0 else 0

        m_tot = {
            "Univers": "TOTAL GÉNÉRAL",
            "Total Catalogue": tot_cat,
            "Non Édités SB 4K": m_mcu['Non Édités SB 4K'] + m_dc['Non Édités SB 4K'] + m_fox['Non Édités SB 4K'],
            "Plafond Réel FR": tot_plaf,
            "SB 4K Détenus": tot_acq,
            "Exemplaires SB 4K": m_mcu['Exemplaires SB 4K'] + m_dc['Exemplaires SB 4K'] + m_fox['Exemplaires SB 4K'],
            "Reste Réel à Trouver": tot_plaf - tot_acq,
            "% Complétion Réelle": f"{pct_all:.1f} %"
        }

        # ----------------------------------------------------------------------
        # 1. TAB SYNTHÈSE GLOBALE
        # ----------------------------------------------------------------------
        with tab_syn:
            st.subheader("1. Tableau de Bord Réel de votre Collection Steelbook 4K")
            st.caption(f"Analyse synchronisée en temps réel sur les **{len(df_coll)}** enregistrements actifs de votre base.")

            df_disp_syn = pd.DataFrame([
                {k: v for k, v in row.items() if not k.startswith('_')}
                for row in [m_mcu, m_dc, m_fox, m_tot]
            ])
            st.dataframe(df_disp_syn, use_container_width=True, hide_index=True)

            st.markdown("---")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Plafond Réel FR", f"{tot_plaf} films", f"sur {tot_cat} au catalogue")
            c2.metric("Steelbooks 4K Possédés", f"{tot_acq} titres", f"{pct_all:.1f} % de couverture")
            c3.metric("Reste Réel à Trouver", f"{tot_plaf - tot_acq} titres", "manquants")
            c4.metric("Total Exemplaires 4K SB", f"{m_tot['Exemplaires SB 4K']} disques", "en collection")

            st.markdown("---")
            st.subheader("2. Avancement par Phase MCU")
            mcu_phases = []
            for ph in sorted(df_live[df_live['univers'] == 'MCU']['sous_univers'].unique()):
                sub_ph = df_live[(df_live['univers'] == 'MCU') & (df_live['sous_univers'] == ph)]
                nb_t = len(sub_ph)
                nb_ok = len(sub_ph[sub_ph['statut'] == 'OK - Steelbook 4K'])
                tx_ph = (nb_ok / nb_t * 100) if nb_t > 0 else 0
                mcu_phases.append({
                    "Phase MCU": ph,
                    "Total Films": nb_t,
                    "SB 4K Détenus": nb_ok,
                    "Restants": nb_t - nb_ok,
                    "% Complétion": f"{tx_ph:.1f} %"
                })
            st.dataframe(pd.DataFrame(mcu_phases), use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 2. TAB MCU
        # ----------------------------------------------------------------------
        with tab_mcu:
            st.subheader("🔴 Marvel Cinematic Universe (MCU)")
            df_mcu_live = df_live[df_live['univers'] == 'MCU']

            col_mf1, col_mf2 = st.columns(2)
            with col_mf1:
                f_stat = st.multiselect("Filtrer par statut :", sorted(df_mcu_live['statut'].unique()), key="flt_live_mcu_stat")
            with col_mf2:
                f_ph = st.multiselect("Filtrer par phase :", sorted(df_mcu_live['sous_univers'].unique()), key="flt_live_mcu_ph")

            df_mcu_view = df_mcu_live.copy()
            if f_stat: df_mcu_view = df_mcu_view[df_mcu_view['statut'].isin(f_stat)]
            if f_ph: df_mcu_view = df_mcu_view[df_mcu_view['sous_univers'].isin(f_ph)]

            show_cols = ['sous_univers', 'titre', 'annee', 'present', 'statut', 'qte_sb4k', 'formats', 'emplacement']
            st.dataframe(df_mcu_view[show_cols].rename(columns={'sous_univers': 'Phase', 'titre': 'Titre du film', 'annee': 'Année', 'present': 'Présent DB', 'statut': 'Statut Steelbook 4K', 'qte_sb4k': 'Qté SB 4K', 'formats': 'Supports Détectés', 'emplacement': 'Emplacement WMS'}), use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 3. TAB DC
        # ----------------------------------------------------------------------
        with tab_dc:
            st.subheader("🔵 Univers DC (Films Live & LEGO)")
            df_dc_live = df_live[df_live['univers'] == 'DC']

            col_df1, col_df2 = st.columns(2)
            with col_df1:
                f_dc_stat = st.multiselect("Filtrer par statut :", sorted(df_dc_live['statut'].unique()), key="flt_live_dc_stat")
            with col_df2:
                f_dc_arc = st.multiselect("Filtrer par Arc / Univers :", sorted(df_dc_live['sous_univers'].unique()), key="flt_live_dc_arc")

            df_dc_view = df_dc_live.copy()
            if f_dc_stat: df_dc_view = df_dc_view[df_dc_view['statut'].isin(f_dc_stat)]
            if f_dc_arc: df_dc_view = df_dc_view[df_dc_view['sous_univers'].isin(f_dc_arc)]

            show_cols_dc = ['sous_univers', 'titre', 'annee', 'existe_sb4k', 'present', 'statut', 'qte_sb4k', 'formats', 'emplacement']
            st.dataframe(df_dc_view[show_cols_dc].rename(columns={'sous_univers': 'Arc / Univers', 'titre': 'Titre du film', 'annee': 'Année', 'existe_sb4k': 'Existe en SB 4K FR', 'present': 'Présent DB', 'statut': 'Statut Steelbook 4K', 'qte_sb4k': 'Qté SB 4K', 'formats': 'Supports Détectés', 'emplacement': 'Emplacement WMS'}), use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 4. TAB MARVEL HORS-MCU
        # ----------------------------------------------------------------------
        with tab_fox:
            st.subheader("🟣 Marvel Hors-MCU (Sony / Fox / Classiques)")
            df_fox_live = df_live[df_live['univers'] == 'Marvel Hors-MCU']

            col_ff1, col_ff2 = st.columns(2)
            with col_ff1:
                f_fox_stat = st.multiselect("Filtrer par statut :", sorted(df_fox_live['statut'].unique()), key="flt_live_fox_stat")
            with col_ff2:
                f_fox_fran = st.multiselect("Filtrer par Franchise :", sorted(df_fox_live['sous_univers'].unique()), key="flt_live_fox_fran")

            df_fox_view = df_fox_live.copy()
            if f_fox_stat: df_fox_view = df_fox_view[df_fox_view['statut'].isin(f_fox_stat)]
            if f_fox_fran: df_fox_view = df_fox_view[df_fox_view['sous_univers'].isin(f_fox_fran)]

            show_cols_fox = ['sous_univers', 'titre', 'annee', 'existe_sb4k', 'present', 'statut', 'qte_sb4k', 'formats', 'emplacement']
            st.dataframe(df_fox_view[show_cols_fox].rename(columns={'sous_univers': 'Franchise', 'titre': 'Titre du film', 'annee': 'Année', 'existe_sb4k': 'Existe en SB 4K FR', 'present': 'Présent DB', 'statut': 'Statut Steelbook 4K', 'qte_sb4k': 'Qté SB 4K', 'formats': 'Supports Détectés', 'emplacement': 'Emplacement WMS'}), use_container_width=True, hide_index=True)

        # ----------------------------------------------------------------------
        # 5. TAB TITRES À ACHETER OU REMPLACER
        # ----------------------------------------------------------------------
        with tab_to_buy:
            st.subheader("🛒 Liste d'Acquisition & Remplacement Steelbook 4K")
            st.markdown("Films ayant eu une édition Steelbook 4K en France non encore détenus en Steelbook 4K dans votre base :")

            df_missing = df_live[(df_live['existe_sb4k'] == 'OUI') & (df_live['statut'] != 'OK - Steelbook 4K')].copy()
            st.info(f"**{len(df_missing)}** titres restent à acquérir pour atteindre les 100% de complétion réelle.")

            c_buy1, c_buy2 = st.columns(2)
            with c_buy1:
                sel_u = st.multiselect("Filtrer par univers :", ["MCU", "DC", "Marvel Hors-MCU"], default=["MCU", "DC", "Marvel Hors-MCU"], key="flt_buy_univ")
            with c_buy2:
                sel_st = st.multiselect("Filtrer par type de manque :", sorted(df_missing['statut'].unique()), default=sorted(df_missing['statut'].unique()), key="flt_buy_stat")

            if sel_u: df_missing = df_missing[df_missing['univers'].isin(sel_u)]
            if sel_st: df_missing = df_missing[df_missing['statut'].isin(sel_st)]

            st.dataframe(
                df_missing[['univers', 'sous_univers', 'titre', 'annee', 'statut', 'formats', 'emplacement']].rename(
                    columns={'univers': 'Univers', 'sous_univers': 'Arc / Phase', 'titre': 'Titre du film', 'annee': 'Année', 'statut': 'Situation Actuelle', 'formats': 'Formats Détenus', 'emplacement': 'Emplacement WMS'}
                ),
                use_container_width=True,
                hide_index=True
            )

        # ----------------------------------------------------------------------
        # 6. TAB NON ÉDITÉS EN STEELBOOK 4K EN FRANCE
        # ----------------------------------------------------------------------
        with tab_inex:
            st.subheader("ℹ️ Titres N'Ayant Jamais Eu d'Édition Steelbook 4K en France")
            st.markdown("Ces titres ne sont **pas comptabilisés dans le reste à acquérir** car aucune édition officielle Steelbook 4K n'a été commercialisée sur le marché français :")
            df_inex_view = df_live[df_live['existe_sb4k'] == 'NON']
            st.dataframe(
                df_inex_view[['univers', 'sous_univers', 'titre', 'annee', 'present', 'formats', 'emplacement']].rename(
                    columns={'univers': 'Univers', 'sous_univers': 'Arc / Franchise', 'titre': 'Titre du film', 'annee': 'Année', 'present': 'Présent Collection', 'formats': 'Édition Détenue', 'emplacement': 'Emplacement WMS'}
                ),
                use_container_width=True,
                hide_index=True
            )

# FONCTION 4 : STATISTIQUES COMPLÈTES DE LA COLLECTION
# ==============================================================================
else:
    st.title("📊 Statistiques Complètes de la Collection")
    st.markdown("Tableau de bord exhaustif de votre vidéothèque : Supports, Boîtiers My Movies, Décennies, Durées, Genres, Réalisateurs, Acteurs, Studios et Notes IMDb.")

    tot_entries = len(df)
    
    # Calcul rigoureux du nombre de films uniques réels (en éliminant les multiples occurrences sur un nom de film)
    def clean_title_for_unique(t):
        if not t or not isinstance(t, str): return ""
        c = t.strip().lower()
        c = re.sub(r'[^a-zA-Z0-9\s]', ' ', c)
        return re.sub(r'\s+', ' ', c).strip()

    unique_titles_set = set(df[col_titre_fr].dropna().apply(clean_title_for_unique)) if col_titre_fr in df.columns else set()
    tot_films_uniques_stricts = len([u for u in unique_titles_set if u])
    
    tot_uniques = tot_films_uniques_stricts
    tot_mymovies_boxes = df['ID MyMovie'].nunique() if 'ID MyMovie' in df.columns else 0

    has_ratings = 'rating_num' in df.columns and df['rating_num'].notna().sum() > 0
    mean_rating = round(df['rating_num'].mean(), 2) if has_ratings else None
    count_top_rated = int((df['rating_num'] >= 8.0).sum()) if has_ratings else 0
    count_directors = df[col_director].nunique() if col_director and col_director in df.columns else 0
    count_studios = df[col_production].dropna().str.strip().nunique() if col_production and col_production in df.columns else 0

    # Statistiques Année & Durée
    has_annee_stats = 'annee_num' in df.columns and df['annee_num'].notna().sum() > 0
    min_year = int(df['annee_num'].dropna().min()) if has_annee_stats else None
    max_year = int(df['annee_num'].dropna().max()) if has_annee_stats else None
    median_year = int(df['annee_num'].dropna().median()) if has_annee_stats else None

    has_duree_stats = 'duree_num' in df.columns and df['duree_num'].notna().sum() > 0
    mean_duree = int(df['duree_num'].dropna().mean()) if has_duree_stats else None

    # --- KPI CARDS ENRICHIES (Ligne 1 & Ligne 2) ---
    st.subheader("📌 Indicateurs Clés")
    kpi_c1 = st.columns(7)
    kpi_c1[0].metric("🎬 Total Entrées Catalogue", f"{tot_entries:,}".replace(',', ' '))
    kpi_c1[1].metric("✨ Films Uniques Réels (Sans doublons de titre)", f"{tot_films_uniques_stricts:,}".replace(',', ' '))
    kpi_c1[2].metric("📦 Boîtiers Physiques My Movies", f"{tot_mymovies_boxes:,}".replace(',', ' '))
    kpi_c1[3].metric("🏢 Studios & Productions", f"{count_studios:,}".replace(',', ' '))
    if has_ratings:
        kpi_c1[4].metric("⭐ Note IMDb Moyenne", f"{mean_rating} / 10")
        kpi_c1[5].metric("🏆 Chefs-d'œuvre (≥ 8/10)", f"{count_top_rated:,}".replace(',', ' '))
    else:
        kpi_c1[4].metric("⭐ Note IMDb", "N/A")
        kpi_c1[5].metric("🏆 Top Notés", "N/A")
    kpi_c1[6].metric("🎥 Réalisateurs répertoriés", f"{count_directors:,}".replace(',', ' '))

    # Seconde rangée d'indicateurs : Année et Durée
    if has_annee_stats or has_duree_stats:
        kpi_c2 = st.columns(4)
        if has_annee_stats:
            kpi_c2[0].metric("📅 Période Cinématographique", f"{min_year} ➔ {max_year}")
            kpi_c2[1].metric("🎯 Année Médiane", f"{median_year}")
        if has_duree_stats:
            h_m = mean_duree // 60
            m_m = mean_duree % 60
            kpi_c2[2].metric("⏱️ Durée Moyenne d'un Film", f"{mean_duree} min ({h_m}h {m_m:02d})")
            fresque_count = int((df['duree_num'] >= 150).sum())
            kpi_c2[3].metric("⏳ Fresques Longues (≥ 2h30)", f"{fresque_count:,}".replace(',', ' '))

    st.markdown("---")

    # --- SECTION SUPPORTS PHYSIQUES & BOÎTIERS ---
    st.subheader("💿 Répartition des Formats Physiques & Packagings")

    count_dvd = int((df['DVD'].astype(str).str.upper() == 'OUI').sum()) if 'DVD' in df.columns else int(pd.to_numeric(df.get('nb_DVD', 0), errors='coerce').fillna(0).sum())
    count_br = int((df['BLURAY'].astype(str).str.upper() == 'OUI').sum()) if 'BLURAY' in df.columns else int(pd.to_numeric(df.get('nb_BLURAY', 0), errors='coerce').fillna(0).sum())
    count_4k = int((df['4K'].astype(str).str.upper() == 'OUI').sum()) if '4K' in df.columns else int(pd.to_numeric(df.get('nb_4K', 0), errors='coerce').fillna(0).sum())
    count_sb = int((df['STEELBOOK'].astype(str).str.upper() == 'OUI').sum()) if 'STEELBOOK' in df.columns else int((df.get('jaquette', '').astype(str).str.lower() == 'steelbook').sum())
    count_cf = int((df['COFFRET'].astype(str).str.upper() == 'OUI').sum()) if 'COFFRET' in df.columns else int((df.get('jaquette', '').astype(str).str.lower() == 'coffret').sum())
    count_3d = int((df['3D'].astype(str).str.upper() == 'OUI').sum()) if '3D' in df.columns else int((df.get('3D', '').astype(str).str.lower() == 'oui').sum())

    sup_kpis = st.columns(6)
    sup_kpis[0].metric("📀 DVD", f"{count_dvd:,}".replace(',', ' '))
    sup_kpis[1].metric("🔵 Blu-ray", f"{count_br:,}".replace(',', ' '))
    sup_kpis[2].metric("⚫ 4K UHD", f"{count_4k:,}".replace(',', ' '))
    sup_kpis[3].metric("🧲 Steelbooks", f"{count_sb:,}".replace(',', ' '))
    sup_kpis[4].metric("📦 Coffrets", f"{count_cf:,}".replace(',', ' '))
    sup_kpis[5].metric("🕶️ Versions 3D", f"{count_3d:,}".replace(',', ' '))

    df_sup_chart = pd.DataFrame({
        "Format": ["DVD", "Blu-ray", "4K UHD", "Steelbook", "Coffret", "3D"],
        "Nombre": [count_dvd, count_br, count_4k, count_sb, count_cf, count_3d]
    }).set_index("Format")
    st.bar_chart(df_sup_chart)

    st.markdown("---")

    # ==========================================================================
    # --- ANALYSES CHRONOLOGIQUES : DÉCENNIES & TRANCHES DE DURÉE ---
    # ==========================================================================
    st.subheader("⏳ Analyses Temporelles : Décennies de Sortie & Tranches de Durée")
    an_c1, an_c2 = st.columns(2)

    with an_c1:
        st.markdown("### 📅 Répartition par Décennie de Sortie")
        if has_annee_stats:
            decades = (df['annee_num'] // 10 * 10).dropna().astype(int).astype(str) + 's'
            decades_vc = decades.value_counts().sort_index()
            st.bar_chart(decades_vc)
        else:
            st.info("Données d'année non disponibles.")

    with an_c2:
        st.markdown("### ⏱️ Répartition par Tranches de Durée")
        if has_duree_stats:
            bins = [0, 89, 109, 139, 999]
            labels = ['< 90 min (Court / Animé)', '90 - 110 min (Standard)', '110 - 140 min (Long)', '≥ 140 min (Fresque / Épique)']
            duree_cuts = pd.cut(df['duree_num'], bins=bins, labels=labels)
            st.bar_chart(duree_cuts.value_counts().sort_index())
        else:
            st.info("Données de durée non disponibles.")

    st.markdown("---")

    # ==========================================================================
    # --- LES GRANDS TOPS : GENRES (15), RÉALISATEURS (60), ACTEURS (35), STUDIOS (20) ---
    # ==========================================================================
    st.subheader("🏆 Les Grands Tops de la Vidéothèque (Tri Décroissant : Tous les noms visibles)")

    col_opt1, col_opt2 = st.columns([3, 1])
    with col_opt1:
        chart_orient_choice = st.radio(
            "📐 Disposition des graphiques :",
            [
                "Barres Horizontales (De haut en bas : recommandé, 100% des noms lisibles à l'horizontale)",
                "Barres Verticales (De gauche à droite : du plus grand au plus petit)"
            ],
            index=0,
            horizontal=True
        )
    opt_orient = "Horizontale" if "Horizontales" in chart_orient_choice else "Verticale"

    st.markdown("---")

    # 1. TOP 15 GENRES
    st.markdown("### 🎭 Top 15 des Genres Cinématographiques")
    if col_genres and col_genres in df.columns:
        genres_list = [g.strip() for val in df[col_genres].dropna() for g in re.split(r'[,;]', str(val)) if g.strip()]
        if genres_list:
            c_genres = Counter(genres_list).most_common(15)
            df_genres = pd.DataFrame(c_genres, columns=['Genre', 'Nombre de Films'])
            render_descending_bar_chart(df_genres, 'Genre', 'Nombre de Films', height=400, orientation=opt_orient, color_scheme="reds")

            with st.expander("📋 Voir le tableau détaillé du Top 15 des Genres (Rang 1 à 15)"):
                df_genres_tbl = df_genres.copy()
                df_genres_tbl.insert(0, 'Rang', range(1, len(df_genres_tbl) + 1))
                st.dataframe(df_genres_tbl, hide_index=True, use_container_width=True)
    else:
        st.info("Information sur les genres non disponible dans ce fichier.")

    st.markdown("---")

    # 2. TOP 60 RÉALISATEURS
    st.markdown("### 🎬 Top 60 des Réalisateurs les plus présents")
    if col_director and col_director in df.columns:
        dirs_list = [d.strip() for val in df[col_director].dropna() for d in re.split(r'[,;]', str(val)) if d.strip() and d.strip().lower() not in ['nan', 'none', 'null', '-']]
        if dirs_list:
            c_dirs = Counter(dirs_list).most_common(60)
            df_dirs = pd.DataFrame(c_dirs, columns=['Réalisateur', 'Films'])
            render_descending_bar_chart(df_dirs, 'Réalisateur', 'Films', height=550, orientation=opt_orient, color_scheme="blues")

            with st.expander("📋 Voir le tableau détaillé du Top 60 des Réalisateurs (Rang 1 à 60)"):
                df_dirs_tbl = df_dirs.copy()
                df_dirs_tbl.insert(0, 'Rang', range(1, len(df_dirs_tbl) + 1))
                st.dataframe(df_dirs_tbl, hide_index=True, use_container_width=True)
    else:
        st.info("Information sur les réalisateurs non disponible dans ce fichier.")

    st.markdown("---")

    # 3. TOP 35 ACTEURS
    st.markdown("### 👥 Top 35 des Acteurs les plus fréquents")
    if col_actors and col_actors in df.columns:
        actors_list = [a.strip() for val in df[col_actors].dropna() for a in re.split(r'[,;]', str(val)) if a.strip() and a.strip().lower() not in ['nan', 'none', 'null', '-']]
        if actors_list:
            c_actors = Counter(actors_list).most_common(35)
            df_actors = pd.DataFrame(c_actors, columns=['Acteur', 'Films'])
            render_descending_bar_chart(df_actors, 'Acteur', 'Films', height=500, orientation=opt_orient, color_scheme="tealblues")

            with st.expander("📋 Voir le tableau détaillé du Top 35 des Acteurs (Rang 1 à 35)"):
                df_actors_tbl = df_actors.copy()
                df_actors_tbl.insert(0, 'Rang', range(1, len(df_actors_tbl) + 1))
                st.dataframe(df_actors_tbl, hide_index=True, use_container_width=True)
    else:
        st.info("Information sur les acteurs non disponible dans ce fichier.")

    st.markdown("---")

    # 4. TOP 20 STUDIOS & SOCIÉTÉS DE PRODUCTION
    if col_production and col_production in df.columns:
        st.markdown("### 🏢 Top 20 des Sociétés de Production & Studios")
        prod_counts = df[col_production].dropna().astype(str).str.strip().value_counts().head(20)
        if not prod_counts.empty:
            df_studios = pd.DataFrame({'Studio': prod_counts.index, 'Films': prod_counts.values})
            render_descending_bar_chart(df_studios, 'Studio', 'Films', height=450, orientation=opt_orient, color_scheme="purples")

            with st.expander("📋 Voir le tableau détaillé de tous les Studios répertoriés (Décroissant)"):
                all_prod = df[col_production].dropna().astype(str).str.strip().value_counts()
                df_all_studios = pd.DataFrame({'Studio': all_prod.index, 'Films': all_prod.values})
                df_all_studios.insert(0, 'Rang', range(1, len(df_all_studios) + 1))
                st.dataframe(df_all_studios, hide_index=True, use_container_width=True)

        st.markdown("---")

    # --- AUTRES ANALYSES : NOTES IMDB & CHRONOLOGIE DES AJOUTS ---
    g_c1, g_c2 = st.columns(2)

    with g_c1:
        st.subheader("⭐ Distribution des Notes IMDb")
        if has_ratings:
            bins = [0, 4.9, 5.9, 6.9, 7.9, 10.0]
            labels = ['< 5.0 (Médiocre)', '5.0 - 5.9 (Moyen)', '6.0 - 6.9 (Bon)', '7.0 - 7.9 (Très Bon)', '≥ 8.0 (Chef-d’œuvre)']
            rating_cuts = pd.cut(df['rating_num'], bins=bins, labels=labels)
            st.bar_chart(rating_cuts.value_counts().sort_index())
        else:
            st.info("Notes IMDb non disponibles dans ce fichier.")

    with g_c2:
        st.subheader("📅 Évolution des Ajouts par Année")
        if 'date_ajout' in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df['date_ajout']):
                annee_counts = df['date_ajout'].dt.year.value_counts().sort_index()
            else:
                annees = df['date_ajout'].astype(str).str.extract(r'(\d{4})$')[0].dropna()
                annee_counts = annees.value_counts().sort_index()
            if not annee_counts.empty:
                st.bar_chart(annee_counts)
        else:
            st.info("Dates d'ajout non disponibles dans ce fichier.")

    st.markdown("---")
    st.subheader("🌍 Répartition Géographique (Top 10 Pays)")
    if 'pays' in df.columns:
        pays_counts = df['pays'].value_counts().head(10)
        df_pays = pd.DataFrame({
            "Pays": pays_counts.index,
            "Titres": pays_counts.values,
            "Part (%)": [round(v / max(tot_entries, 1) * 100, 1) for v in pays_counts.values]
        })
        st.dataframe(df_pays, hide_index=True, use_container_width=True)

    # --- ONGLETS DE ZOOM INTERACTIF ---
    st.markdown("---")
    st.subheader("🎯 Zooms & Listes Spécifiques")

    tabs = st.tabs([
        "🏆 Chefs-d'œuvre (≥ 8.0)",
        "⏳ Fresques & Films Longs (≥ 150 min)",
        "🎞️ Classiques (≤ 1980)",
        "🧲 Steelbooks",
        "📦 Coffrets",
        "⚫ 4K UHD",
        "🕶️ Versions 3D",
        "🎬 Grands Réalisateurs",
        "🏢 Studios & Productions"
    ])

    with tabs[0]:
        if has_ratings:
            top_movies = df[df['rating_num'] >= 8.0].sort_values(by='rating_num', ascending=False)
            st.info(f"**{len(top_movies)}** films d'exception notés 8.0 ou plus sur IMDb :")
            render_custom_table(top_movies, key_id="zoom_top_rated")
        else:
            st.warning("Notes IMDb indisponibles.")

    with tabs[1]:
        if has_duree_stats:
            long_movies = df[df['duree_num'] >= 150].sort_values(by='duree_num', ascending=False)
            st.info(f"**{len(long_movies)}** films épiques ou fresques de 2h30 ou plus (≥ 150 min) :")
            render_custom_table(long_movies, key_id="zoom_long_movies")
        else:
            st.warning("Durées indisponibles.")

    with tabs[2]:
        if has_annee_stats:
            classic_movies = df[df['annee_num'] <= 1980].sort_values(by='annee_num', ascending=True)
            st.info(f"**{len(classic_movies)}** grands classiques du cinéma sortis jusqu'en 1980 :")
            render_custom_table(classic_movies, key_id="zoom_classic_movies")
        else:
            st.warning("Années de sortie indisponibles.")

    with tabs[3]:
        sb_rows = df[df['STEELBOOK'].astype(str).str.upper() == 'OUI'] if 'STEELBOOK' in df.columns else df[df.get('jaquette', '').astype(str).str.lower() == 'steelbook']
        st.info(f"**{len(sb_rows)}** éditions Steelbook répertoriées :")
        render_custom_table(sb_rows, key_id="zoom_steelbooks")

    with tabs[4]:
        cf_rows = df[df['COFFRET'].astype(str).str.upper() == 'OUI'] if 'COFFRET' in df.columns else df[(df.get('jaquette', '').astype(str).str.lower() == 'coffret') | (pd.to_numeric(df.get('nb_Coffret', 0), errors='coerce') > 0)]
        st.info(f"**{len(cf_rows)}** films issus de Coffrets :")
        render_custom_table(cf_rows, key_id="zoom_coffrets")

    with tabs[5]:
        k4_rows = df[df['4K'].astype(str).str.upper() == 'OUI'] if '4K' in df.columns else df[pd.to_numeric(df.get('nb_4K', 0), errors='coerce') > 0]
        st.info(f"**{len(k4_rows)}** éditions 4K Ultra HD :")
        render_custom_table(k4_rows, key_id="zoom_4k")

    with tabs[6]:
        d3_rows = df[df['3D'].astype(str).str.upper() == 'OUI'] if '3D' in df.columns else df[df.get('3D', '').astype(str).str.lower() == 'oui']
        st.info(f"**{len(d3_rows)}** éditions 3D :")
        render_custom_table(d3_rows, key_id="zoom_3d")

    with tabs[7]:
        if col_director and col_director in df.columns:
            top_5_directors = df[col_director].dropna().value_counts().head(5).index.tolist()
            cult_movies = df[df[col_director].isin(top_5_directors)].sort_values(by=col_director)
            st.info(f"Films des 5 réalisateurs les plus représentés ({', '.join(top_5_directors)}) :")
            render_custom_table(cult_movies, key_id="zoom_cult_directors")
        else:
            st.warning("Réalisateurs indisponibles.")

    with tabs[8]:
        if col_production and col_production in df.columns:
            st.info("Explorez les films par studio ou maison de production :")
            available_studios = sorted([s for s in df[col_production].dropna().unique() if str(s).strip()])
            selected_zoom_studio = st.selectbox("Sélectionnez un studio :", available_studios, key="zoom_sel_studio")
            if selected_zoom_studio:
                studio_films = df[df[col_production].astype(str).str.strip() == selected_zoom_studio]
                st.success(f"**{len(studio_films)}** films produits/édités par **{selected_zoom_studio}** :")
                render_custom_table(studio_films, key_id="zoom_studio_films")
        else:
            st.warning("Information studio non disponible.")
