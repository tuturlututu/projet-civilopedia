"""
corpus.py — Étape 1 du RAG Civilopédia : du fichier Freeciv brut au corpus indexable.

Lit les fichiers data/classic/*.ruleset et data/helpdata.txt, produit une liste de
chunks (1 entité = 1 chunk) et l'écrit dans corpus.jsonl.

Utilisation :
    python corpus.py            # écrit corpus.jsonl et affiche les stats par type
Ou depuis ingest.py :
    from corpus import construire_corpus
"""

import json
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- configuration
DATA_DIR = Path("freeciv/data")
RULESET_DIR = DATA_DIR / "classic"
HELPDATA = DATA_DIR / "helpdata.txt"
FR_PO = DATA_DIR / "fr.po"          # optionnel : translations/core/fr.po de Freeciv
SORTIE = Path("corpus.jsonl")
RULESET_VERSION = "3.3"             # à ajuster selon la version de Freeciv récupérée

TAILLE_MAX = 1200                   # au-delà (en caractères), un texte d'aide est re-découpé
HELP_EXCLUS = {"help_copying"}      # texte de la licence GPL : bruit pour le RAG


# ======================================================================
# 1. Lecture du format "registry" de Freeciv (INI enrichi)
# ======================================================================
class _Lecteur:
    """Petit analyseur caractère par caractère.

    Gère : [sections], clé = valeur, chaînes "..." avec continuations \\,
    _("...") (marqueur de traduction), listes a, b, c, tables { ... },
    commentaires ; et #.
    """

    def __init__(self, texte):
        self.t = texte
        self.i = 0

    def car(self, decalage=0):
        j = self.i + decalage
        return self.t[j] if j < len(self.t) else ""

    def sauter_espaces(self, newlines=False):
        while self.car():
            c = self.car()
            if c in " \t\r" or (newlines and c == "\n"):
                self.i += 1
            elif newlines and c in ";#":
                self.sauter_ligne()
            else:
                break

    def sauter_ligne(self):
        while self.car() and self.car() != "\n":
            self.i += 1

    def chaine(self):
        """Lit une chaîne entre guillemets (self.car() == '"')."""
        self.i += 1
        out = []
        while self.car():
            c = self.car()
            if c == "\\":
                n = self.car(1)
                if n == "\n":
                    pass                      # continuation de ligne : on recolle
                elif n == "n":
                    out.append("\n")
                else:
                    out.append(n)             # \" -> "   \\ -> \
                self.i += 2
            elif c == '"':
                self.i += 1
                break
            else:
                out.append(c)
                self.i += 1
        return "".join(out)

    def scalaire(self):
        c = self.car()
        if c == '"':
            return self.chaine()
        if c == "_" and self.car(1) == "(":   # _("...") : on garde le texte
            self.i += 2
            self.sauter_espaces(newlines=True)
            s = self.chaine()
            self.sauter_espaces(newlines=True)
            if self.car() == ")":
                self.i += 1
            return s
        m = re.compile(r"[^\s,}]+").match(self.t, self.i)
        self.i = m.end()
        tok = m.group()
        return int(tok) if re.fullmatch(r"-?\d+", tok) else tok

    def table(self):
        """{ "type", "name", "range" \\n "Tech", "X", "Player" } -> liste de lignes."""
        self.i += 1
        lignes, courante = [], []
        while self.car():
            self.sauter_espaces()
            c = self.car()
            if c == "}":
                self.i += 1
                break
            if c == "\n":
                if courante:
                    lignes.append(courante)
                    courante = []
                self.i += 1
            elif c in ";#":
                self.sauter_ligne()
            elif c == ",":
                self.i += 1
            else:
                courante.append(self.scalaire())
        if courante:
            lignes.append(courante)
        return lignes

    def valeur(self):
        """Lit la valeur d'une clé : un scalaire, une liste ou une table."""
        items = []
        self.sauter_espaces()
        if self.car() == "\n":                # "reqs =" puis table à la ligne suivante
            self.sauter_espaces(newlines=True)
        while self.car():
            if self.car() == "{":
                items.append(self.table())
            else:
                items.append(self.scalaire())
            self.sauter_espaces()
            if self.car() == ",":
                self.i += 1
                self.sauter_espaces(newlines=True)
                continue
            break
        if not items:
            return ""
        return items[0] if len(items) == 1 else items


def lire_registry(chemin):
    """Retourne {nom_section: {clé: valeur}} en conservant l'ordre du fichier."""
    lec = _Lecteur(Path(chemin).read_text(encoding="utf-8"))
    sections, courante = {}, None
    while lec.car():
        lec.sauter_espaces(newlines=True)
        c = lec.car()
        if not c:
            break
        if c == "[":
            fin = lec.t.index("]", lec.i)
            nom = lec.t[lec.i + 1:fin].strip()
            courante = sections.setdefault(nom, {})
            lec.i = fin + 1
        elif c == "*":                        # *include "..."
            lec.sauter_ligne()
        else:
            m = re.compile(r"([\w.]+)\s*=").match(lec.t, lec.i)
            if not m:                         # ligne inattendue : on l'ignore
                lec.sauter_ligne()
                continue
            lec.i = m.end()
            v = lec.valeur()
            if courante is not None:
                courante[m.group(1)] = v
    return sections


# ======================================================================
# 2. Utilitaires de mise en forme
# ======================================================================
def charger_traductions(chemin=FR_PO):
    """msgid -> msgstr à partir d'un .po (entrées simples, sur une ligne)."""
    if not Path(chemin).exists():
        return {}
    trad, msgid = {}, None
    for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
        if ligne.startswith("msgid "):
            msgid = ligne[7:-1]
        elif ligne.startswith("msgstr ") and msgid:
            s = ligne[8:-1]
            if s:
                trad[msgid] = s
            msgid = None
    return trad


TRAD = {}


def nettoyer_nom(nom):
    """'?help:Overview' -> 'Overview'  (retire les qualificatifs de traduction)."""
    return re.sub(r"^\?[^:]+:", "", str(nom))


def fr(nom):
    """Nom français entre parenthèses si une traduction existe : 'Colosseum (Colisée)'."""
    nom_brut = str(nom)
    nom = nettoyer_nom(nom_brut)
    t = TRAD.get(nom_brut) or TRAD.get(nom)
    t = nettoyer_nom(t) if t else None
    return f"{nom} ({t})" if t and t != nom else nom


def en_liste(v):
    if v in ("", None):
        return []
    return v if isinstance(v, list) else [v]


def texte_aide(v):
    """helptext peut être une chaîne ou une liste de paragraphes."""
    paras = [p for p in en_liste(v) if isinstance(p, str)]
    return "\n".join(p.strip() for p in paras if p.strip())


def prerequis(reqs, type_req=None):
    """Extrait les noms d'une table reqs (en sautant la ligne d'en-tête)."""
    if not (isinstance(reqs, list) and reqs and isinstance(reqs[0], list)):
        return []
    entete = [str(x).lower() for x in reqs[0]]
    if "type" not in entete or "name" not in entete:
        return []
    it, iname = entete.index("type"), entete.index("name")
    ipresent = entete.index("present") if "present" in entete else None
    out = []
    for ligne in reqs[1:]:
        if len(ligne) <= max(it, iname):
            continue
        if ipresent is not None and len(ligne) > ipresent and str(ligne[ipresent]).upper() == "FALSE":
            continue
        if type_req is None or str(ligne[it]).lower() == type_req.lower():
            out.append(str(ligne[iname]))
    return out


def chunk(id_, type_, nom, source, texte, **meta):
    return {"id": id_, "type": type_, "nom": nettoyer_nom(nom),
            "ruleset_version": RULESET_VERSION, "source": str(source),
            "texte": texte.strip(), **meta}


# ======================================================================
# 3. Un constructeur de chunks par type d'entité
# ======================================================================
def chunks_units(sections, src, debloque):
    out = []
    for sec, d in sections.items():
        if not sec.startswith("unit_") or "name" not in d:
            continue
        techs = prerequis(d.get("reqs"), "Tech")
        lignes = [
            f"{fr(d['name'])} — unité, classe {d.get('class', '?')}.",
            f"Attaque {d.get('attack')}, défense {d.get('defense')}, "
            f"points de vie {d.get('hitpoints')}, puissance de feu {d.get('firepower')}, "
            f"mouvement {d.get('move_rate')}.",
            f"Coût de production : {d.get('build_cost')} boucliers.",
        ]
        if techs:
            lignes.append("Technologie requise : " + ", ".join(fr(t) for t in techs) + ".")
            for t in techs:
                debloque.setdefault(t, []).append(nettoyer_nom(d["name"]))
        if d.get("obsolete_by") not in (None, "", "None"):
            lignes.append(f"Rendue obsolète par : {fr(d['obsolete_by'])}.")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "unit", d["name"], src, "\n".join(lignes)))
    return out


def chunks_buildings(sections, src, debloque):
    out = []
    genres = {"GreatWonder": "merveille du monde", "SmallWonder": "petite merveille",
              "Improvement": "bâtiment", "Special": "projet spécial", "Convert": "conversion"}
    for sec, d in sections.items():
        if not sec.startswith("building_") or "name" not in d:
            continue
        techs = prerequis(d.get("reqs"), "Tech")
        obso = prerequis(d.get("obsolete_by"))
        genre = d.get("genus", "Improvement")
        lignes = [
            f"{fr(d['name'])} — {genres.get(genre, genre)}.",
            f"Coût de production : {d.get('build_cost')} boucliers. "
            f"Entretien : {d.get('upkeep', 0)} or par tour.",
        ]
        if techs:
            lignes.append("Technologie requise : " + ", ".join(fr(t) for t in techs) + ".")
            for t in techs:
                debloque.setdefault(t, []).append(nettoyer_nom(d["name"]))
        if obso:
            lignes.append("Devient obsolète avec : " + ", ".join(fr(o) for o in obso) + ".")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "building", d["name"], src, "\n".join(lignes), genre=genre))
    return out


def chunks_techs(sections, src, debloque):
    out = []
    for sec, d in sections.items():
        if not sec.startswith("advance_") or "name" not in d:
            continue
        nom = nettoyer_nom(d["name"])
        reqs = [r for r in (d.get("req1"), d.get("req2")) if r not in (None, "", "None")]
        lignes = [f"{fr(d['name'])} — technologie."]
        lignes.append("Prérequis : " + (", ".join(fr(r) for r in reqs) if reqs else "aucun") + ".")
        if d.get("root_req"):
            lignes.append(f"Racine : {fr(d['root_req'])}.")
        if debloque.get(nom):
            lignes.append("Permet de construire : " + ", ".join(fr(x) for x in debloque[nom]) + ".")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "tech", d["name"], src, "\n".join(lignes)))
    return out


def chunks_governments(sections, src):
    out = []
    for sec, d in sections.items():
        if not sec.startswith("government_") or "name" not in d:
            continue
        techs = prerequis(d.get("reqs"), "Tech")
        lignes = [f"{fr(d['name'])} — gouvernement."]
        if techs:
            lignes.append("Technologie requise : " + ", ".join(fr(t) for t in techs) + ".")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "government", d["name"], src, "\n".join(lignes)))
    return out


def chunks_terrain(sections, src):
    out = []
    for sec, d in sections.items():
        if not sec.startswith("terrain_") or "name" not in d:
            continue
        lignes = [
            f"{fr(d['name'])} — terrain, classe {d.get('class', '?')}.",
            f"Production par case : nourriture {d.get('food')}, boucliers {d.get('shield')}, "
            f"commerce {d.get('trade')}.",
            f"Coût de déplacement {d.get('movement_cost')}, bonus de défense {d.get('defense_bonus')} %.",
        ]
        if d.get("irrigation_food_incr"):
            lignes.append(f"Irrigation : +{d['irrigation_food_incr']} nourriture "
                          f"({d.get('irrigation_time')} tours).")
        if d.get("mining_shield_incr"):
            lignes.append(f"Mine : +{d['mining_shield_incr']} boucliers ({d.get('mining_time')} tours).")
        if d.get("transform_result") not in (None, "", "no"):
            lignes.append(f"Transformable en : {fr(d['transform_result'])}.")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "terrain", d["name"], src, "\n".join(lignes)))
    return out


def chunks_extras(sections, src):
    """Routes, mines, irrigation, ressources... = les 'extras' de terrain.ruleset.

    Le sujet les appelle « improvement » (aménagements) : on garde ce type.
    """
    out = []
    for sec, d in sections.items():
        if not sec.startswith("extra_") or "name" not in d:
            continue
        techs = prerequis(d.get("reqs"), "Tech")
        lignes = [f"{fr(d['name'])} — aménagement de terrain (catégorie {d.get('category', '?')})."]
        causes = [str(c) for c in en_liste(d.get("causes"))]
        if causes:
            lignes.append("Origine : " + ", ".join(causes) + ".")
        if techs:
            lignes.append("Technologie requise : " + ", ".join(fr(t) for t in techs) + ".")
        if d.get("build_time"):
            lignes.append(f"Temps de construction : {d['build_time']} tours.")
        aide = texte_aide(d.get("helptext"))
        if aide:
            lignes.append(aide)
        out.append(chunk(sec, "improvement", d["name"], src, "\n".join(lignes)))
    return out


def decouper(paragraphes, taille_max=TAILLE_MAX):
    """Regroupe des paragraphes en blocs <= taille_max, avec 1 paragraphe de chevauchement."""
    blocs, courant = [], []
    for p in paragraphes:
        if courant and sum(len(x) for x in courant) + len(p) > taille_max:
            blocs.append(courant)
            courant = [courant[-1]]           # chevauchement : on reprend le dernier paragraphe
        courant.append(p)
    if courant:
        blocs.append(courant)
    return ["\n".join(b) for b in blocs]


def chunks_help(sections, src):
    out = []
    for sec, d in sections.items():
        if not sec.startswith("help_") or sec in HELP_EXCLUS:
            continue
        paras = [p.strip() for p in en_liste(d.get("text")) if isinstance(p, str) and p.strip()]
        if not paras:                         # help_gen_* : générés par le jeu, sans texte
            continue
        titre = fr(d.get("name", sec))
        blocs = decouper(paras)
        for k, bloc in enumerate(blocs, 1):
            suffixe = f" (partie {k}/{len(blocs)})" if len(blocs) > 1 else ""
            id_ = sec if len(blocs) == 1 else f"{sec}_{k}"
            out.append(chunk(id_, "help", d.get("name", sec), src,
                             f"{titre}{suffixe} — encyclopédie.\n{bloc}"))
    return out


# ======================================================================
# 4. Assemblage
# ======================================================================
def construire_corpus():
    global TRAD
    TRAD = charger_traductions()
    lire = lambda f: lire_registry(RULESET_DIR / f)
    debloque = {}                              # tech -> unités/bâtiments qu'elle débloque

    terrain = lire("terrain.ruleset")
    chunks = []
    chunks += chunks_units(lire("units.ruleset"), RULESET_DIR / "units.ruleset", debloque)
    chunks += chunks_buildings(lire("buildings.ruleset"), RULESET_DIR / "buildings.ruleset", debloque)
    chunks += chunks_techs(lire("techs.ruleset"), RULESET_DIR / "techs.ruleset", debloque)
    chunks += chunks_governments(lire("governments.ruleset"), RULESET_DIR / "governments.ruleset")
    chunks += chunks_terrain(terrain, RULESET_DIR / "terrain.ruleset")
    chunks += chunks_extras(terrain, RULESET_DIR / "terrain.ruleset")
    chunks += chunks_help(lire_registry(HELPDATA), HELPDATA)

    ids = [c["id"] for c in chunks]
    doublons = [i for i, n in Counter(ids).items() if n > 1]
    assert not doublons, f"ids en double : {doublons}"
    return chunks


def ecrire_jsonl(chunks, chemin=SORTIE):
    with open(chemin, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    chunks = construire_corpus()
    ecrire_jsonl(chunks)
    print(f"{len(chunks)} chunks écrits dans {SORTIE}"
          + ("" if TRAD else "  (sans noms français : data/fr.po absent)"))
    for t, n in Counter(c["type"] for c in chunks).most_common():
        print(f"  {t:12s} {n}")
    longs = sorted(chunks, key=lambda c: -len(c["texte"]))[:3]
    print("Chunks les plus longs :", ", ".join(f"{c['id']} ({len(c['texte'])} car.)" for c in longs))
