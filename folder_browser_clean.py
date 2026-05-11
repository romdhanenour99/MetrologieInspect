"""
folder_browser_clean.py
======================
Navigateur de dossiers ROBUSTE pour structure :
Test 1/
  ├── img 1/
  │   ├── Ref_test1_01.jpg (ou .jpeg, case-insensitive)
  │   ├── Test_test1_01_01.jpg (avec espaces autorisés : Test_test1_01 _01.jpg)
  │   ├── Test_test1_01_02.jpg
  │   └── Labels_test1_01.json
  ├── img 2/
  └── ...
"""

import os
import json
from pathlib import Path
from collections import defaultdict


class FolderBrowserClean:
    """Navigateur ROBUSTE pour structure Test 1/img X/*.jpg"""
    
    def __init__(self, root_folder):
        """Initialise le navigateur avec le dossier racine."""
        self.root = Path(root_folder)
        self.current_img_folder = None
        self.current_ref_base = None
        self.ref_list = []
        self.test_list = {}
        self.ref_files = {}      # base → Path
        self.labels_files = {}   # base → Path
        
        if self.root.exists():
            self._scan_folders()
    
    def _scan_folders(self):
        """Scanne TOUS les dossiers img X et trouve les Ref/Test/Labels."""
        self.ref_list = []
        self.test_list = {}
        self.ref_files = {}
        self.labels_files = {}
        
        # Chercher tous les dossiers img X (case-insensitive)
        img_folders = sorted([
            d for d in self.root.iterdir()
            if d.is_dir() and d.name.lower().startswith("img")
        ])
        
        # DEBUG
        print(f"[DEBUG] Dossier racine: {self.root}")
        print(f"[DEBUG] Dossiers img trouvés: {[d.name for d in img_folders]}")
        
        # Scanne TOUS les dossiers img (img 1, img 2, img 3, etc.)
        if img_folders:
            for img_folder in img_folders:
                print(f"[DEBUG] Scannage de: {img_folder}")
                self._scan_img_folder(img_folder)
            self.current_img_folder = img_folders[0]  # Par défaut, le premier
        else:
            print(f"[ERROR] Aucun dossier 'img*' trouvé dans {self.root}")
    
    def _clean_base(self, raw_base):
        """Nettoie la base en supprimant parenthèses et caractères spéciaux.
        Exemple: 'Test1_01 (1)' → 'Test1_01'
        """
        import re
        # Supprimer parenthèses avec contenu: (1), (2), etc.
        cleaned = re.sub(r'\s*\([^)]*\)\s*', '', raw_base)
        # Supprimer espaces multiples
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    
    def _scan_img_folder(self, img_folder):
        """Scanne un dossier img X pour trouver Ref_, Test_, Labels_ (case-insensitive)."""
        # Grouper par base
        bases = defaultdict(lambda: {"ref": None, "tests": [], "labels": None})
        
        exts_image = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        
        files_in_folder = list(img_folder.iterdir())
        print(f"[DEBUG] Fichiers dans {img_folder.name}: {[f.name for f in files_in_folder]}")
        
        for file in files_in_folder:
            if not file.is_file():
                continue
            
            name = file.name  # Nom complet avec extension
            stem = file.stem  # Sans extension
            ext = file.suffix.lower()
            
            # CASE-INSENSITIVE
            name_upper = name.upper()
            stem_upper = stem.upper()
            
            # === REF_ ===
            if stem_upper.startswith("REF_"):
                raw_base = stem[4:].strip()  # Tout après "Ref_"
                base = self._clean_base(raw_base)  # Nettoyer parenthèses
                if ext in exts_image:
                    print(f"[DEBUG] ✅ REF trouvée: {file.name} → raw='{raw_base}' → base='{base}'")
                    bases[base]["ref"] = file
                    self.ref_files[base] = file
            
            # === TEST_ ===
            elif stem_upper.startswith("TEST_"):
                # Nettoyer les espaces : "Test_test1_01 _01" → "Test_test1_01_01"
                clean_stem = stem.replace(" _", "_").replace("_ ", "_")
                base_with_num = clean_stem[5:]  # Tout après "Test_"
                
                # Extraire la base et le numéro
                # "Test1_01_01" → base="Test1_01", num="01"
                parts = base_with_num.rsplit("_", 1)
                if len(parts) == 2:
                    try:
                        raw_base = parts[0]
                        base = self._clean_base(raw_base)  # Nettoyer parenthèses
                        test_num = int(parts[1])
                        if ext in exts_image:
                            print(f"[DEBUG] ✅ TEST trouvée: {file.name} → raw='{raw_base}' → base='{base}', num={test_num}")
                            bases[base]["tests"].append((test_num, file))
                    except (ValueError, TypeError) as e:
                        print(f"[DEBUG] ⚠️  Impossible de parser {file.name}: {e}")
                        pass
            
            # === LABELS_ ===
            elif stem_upper.startswith("LABELS_"):
                raw_base = stem[7:].strip()  # Tout après "Labels_"
                base = self._clean_base(raw_base)  # Nettoyer parenthèses
                if ext == ".json":
                    print(f"[DEBUG] ✅ LABELS trouvée: {file.name} → raw='{raw_base}' → base='{base}'")
                    bases[base]["labels"] = file
                    self.labels_files[base] = file
        
        # Valider et ajouter les bases
        print(f"\n[DEBUG] Bases trouvées avant validation: {list(bases.keys())}")
        for base in sorted(bases.keys()):
            data = bases[base]
            if data["ref"]:  # Au moins une Ref
                print(f"[DEBUG] ✅ BASE VALIDE: '{base}' (ref={data['ref'].name}, tests={len(data['tests'])})")
                self.ref_list.append(base)
                # Trier les tests par numéro
                data["tests"].sort(key=lambda x: x[0])
                self.test_list[base] = [f for _, f in data["tests"]]
            else:
                print(f"[DEBUG] ❌ BASE REJETÉE: '{base}' (pas de Ref)")
        
        print(f"[DEBUG] ✅ SCAN TERMINÉ: {len(self.ref_list)} références trouvées")
    
    def get_references(self):
        """Retourne liste des références (bases)."""
        return self.ref_list
    
    def get_tests_for_reference(self, ref_base):
        """Retourne les fichiers Test_ pour une référence."""
        return self.test_list.get(ref_base, [])
    
    def get_ref_file(self, ref_base):
        """Retourne le chemin du fichier Ref_."""
        # D'abord vérifier le cache
        if ref_base in self.ref_files:
            return self.ref_files[ref_base]
        
        # Sinon chercher dans le dossier
        if not self.current_img_folder:
            return None
        
        # Chercher avec variations (parenthèses, espaces, etc.)
        exts_image = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        for file in self.current_img_folder.iterdir():
            if file.is_file() and file.suffix.lower() in exts_image:
                stem_upper = file.stem.upper()
                if stem_upper.startswith("REF_"):
                    raw_base = file.stem[4:].strip()
                    if self._clean_base(raw_base) == ref_base:
                        return file
        
        return None
    
    def get_labels_file(self, ref_base):
        """Retourne le chemin du fichier Labels_.json."""
        # D'abord vérifier le cache
        if ref_base in self.labels_files:
            return self.labels_files[ref_base]
        
        # Sinon chercher dans le dossier
        if not self.current_img_folder:
            return None
        
        # Chercher avec variations (parenthèses, espaces, etc.)
        for file in self.current_img_folder.iterdir():
            if file.is_file() and file.suffix.lower() == ".json":
                stem_upper = file.stem.upper()
                if stem_upper.startswith("LABELS_"):
                    raw_base = file.stem[7:].strip()
                    if self._clean_base(raw_base) == ref_base:
                        return file
        
        return None
    
    def load_labels(self, ref_base):
        """Charge les annotations JSON."""
        labels_file = self.get_labels_file(ref_base)
        if labels_file and labels_file.exists():
            try:
                with open(labels_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Erreur chargement {labels_file}: {e}")
        return []
    
    def save_labels(self, ref_base, segments):
        """Sauvegarde les annotations JSON."""
        if not self.current_img_folder:
            return False
        
        labels_file = self.current_img_folder / f"Labels_{ref_base}.json"
        try:
            with open(labels_file, 'w', encoding='utf-8') as f:
                json.dump(segments, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Erreur sauvegarde {labels_file}: {e}")
            return False
