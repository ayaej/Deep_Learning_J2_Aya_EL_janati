"""
Bureau d'Analyse Terrestre - OVNI - Partie 2 : Deep Learning
Salle de lecture. Le dossier du 4 juillet.

Ce script se relance seul, du telechargement au dernier chiffre.
"""

import os
import csv
import re
import subprocess
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_STATE = 0

DATA_URL = "https://raw.githubusercontent.com/planetsig/ufo-reports/master/csv-data/ufo-complete-geocoded-time-standardized.csv"
DATA_PATH = "releves_klaxo3.csv"

COLUMNS = [
    "datetime", "city", "state", "country", "shape", "duration_seconds",
    "duration_hours_min", "comments", "date_posted", "latitude", "longitude",
]

FENETRE_DEBUT = "1990-01-01"
FENETRE_FIN = "2014-05-08 23:59:59"  # borne haute exacte de la transmission


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def telecharger():
    if not os.path.exists(DATA_PATH):
        print(f"Telechargement depuis {DATA_URL} ...")
        subprocess.run(["curl", "-L", "-o", DATA_PATH, DATA_URL], check=True)
    else:
        print(f"{DATA_PATH} deja present, pas de re-telechargement.")


def reparer_24h(s):
    m = re.match(r"^(\d{1,2}/\d{1,2}/\d{4}) 24:00$", s.strip())
    if not m:
        return s
    d = pd.to_datetime(m.group(1), format="%m/%d/%Y") + pd.Timedelta(days=1)
    return d.strftime("%m/%d/%Y") + " 00:00"


def charger():
    """Reprend la lecture tolerante de la partie 1 : lignes a 11 champs
    gardees, le reste mis a part (196 lignes, deja documente)."""
    gardees = []
    with open(DATA_PATH, newline="", encoding="utf-8", errors="replace") as f:
        for ligne in csv.reader(f):
            if len(ligne) == 11:
                gardees.append(ligne)
    df = pd.DataFrame(gardees, columns=COLUMNS)
    df["dt"] = pd.to_datetime(df["datetime"].apply(reparer_24h), format="%m/%d/%Y %H:%M", errors="coerce")
    df["date_posted_dt"] = pd.to_datetime(df["date_posted"], format="%m/%d/%Y", errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Phase 0 : refaire les calculs du disparu
# ---------------------------------------------------------------------------

def phase0(df):
    section("PHASE 0 : refaire les calculs du disparu")

    print("Choix de la date : 'dt' (date d'OBSERVATION), pas 'date_posted'.")
    print("Raison : le dossier du disparu parle du comportement des temoins un")
    print("jour donne ('la population regarde le ciel ce jour-la'). Seule la date")
    print("d'observation dit quel jour les gens avaient les yeux au ciel -- la")
    print("date de publication ne dit que quand le Bureau a traite le dossier,")
    print("parfois des annees plus tard (vu en partie 1, phase 8).")

    fenetre = df[(df["dt"] >= FENETRE_DEBUT) & (df["dt"] <= FENETRE_FIN)].copy()
    jours_couverts = (pd.Timestamp(FENETRE_FIN.split(" ")[0]) - pd.Timestamp(FENETRE_DEBUT)).days + 1

    print(f"\nFenetre retenue : {FENETRE_DEBUT} -> {FENETRE_FIN.split(' ')[0]}")
    print("(borne haute = derniere date d'observation presente dans tout le fichier ;")
    print(" borne basse = 1990, comme annonce. Les 7178 relevés anterieurs a 1990")
    print(" sont des souvenirs raconte des annees ou decennies plus tard -- on les")
    print(" laisse de cote pour rester sur la meme fenetre que le disparu.)")
    print(f"Jours couverts : {jours_couverts}")
    print(f"Relevés dans la fenetre : {len(fenetre)}")
    print(f"Moyenne par jour : {len(fenetre) / jours_couverts:.2f}")

    j4 = fenetre[(fenetre['dt'].dt.month == 7) & (fenetre['dt'].dt.day == 4)]
    par_annee_j4 = j4.groupby(j4["dt"].dt.year).size()
    annees_completes = range(1990, 2014)  # 2014 s'arrete en mai, pas de 4 juillet cette annee-la
    moyenne_j4 = par_annee_j4.reindex(annees_completes, fill_value=0).mean()
    print(f"\n4 juillet : {j4['dt'].dt.year.nunique()} annees avec au moins un relevé,")
    print(f"moyenne sur les {len(list(annees_completes))} annees pleinement couvertes (1990-2013,")
    print(f"zeros compris) : {moyenne_j4:.1f} -> arrondi a {round(moyenne_j4)}")

    print("\nJour de la semaine (part de chaque jour dans le total) :")
    jours_pct = (fenetre["dt"].dt.day_name().value_counts(normalize=True) * 100).round(1)
    print(jours_pct.to_string())

    print("\nMois (part de chaque mois dans le total) :")
    mois_pct = (fenetre["dt"].dt.month_name().value_counts(normalize=True) * 100).round(1)
    print(mois_pct.to_string())

    vol_annee = fenetre.groupby(fenetre["dt"].dt.year).size()
    print("\nVolume annuel :")
    print(vol_annee.to_string())
    baisses = vol_annee.diff()
    baisses_completes = baisses[baisses.index < 2014]  # 2014 s'arrete en mai, pas comparable
    baisses_completes = baisses_completes[baisses_completes < 0]
    print(f"\nAnnees PLEINES en BAISSE par rapport a l'annee precedente : {len(baisses_completes)}")
    print(baisses_completes.to_string())
    print(f"-> La croissance n'est donc pas strictement continue annee par annee :")
    print(f"   {len(baisses_completes)} annees reculent malgre tout (sans compter 2014, partielle).")
    print("   La tendance d'ensemble monte bien (293 en 1990 -> 7924 en 2012), mais")
    print("   'continument' decrit une tendance, pas un fait verifie annee par annee.")

    par_jour = fenetre.groupby(fenetre["dt"].dt.date).size().sort_values(ascending=False)
    print(f"\nMaximum de relevés en une seule journee : {par_jour.max()} le {par_jour.idxmax()}")

    top10 = par_jour.head(10).reset_index()
    top10.columns = ["date", "n_releves"]
    top10.insert(0, "rang", range(1, 11))
    print("\nTop 10 des journees les plus chargees :")
    print(top10.to_string(index=False))

    rangs = par_jour.reset_index()
    rangs.columns = ["date", "n"]
    rangs["rang"] = range(1, len(rangs) + 1)
    rangs["date_dt"] = pd.to_datetime(rangs["date"])
    j4_rangs = rangs[(rangs["date_dt"].dt.month == 7) & (rangs["date_dt"].dt.day == 4)]
    print(f"\nMeilleur rang atteint par un 4 juillet dans ce classement : {j4_rangs['rang'].min()}")
    print("(Le record absolu de toute la transmission EST un 4 juillet : 2010-07-04.)")

    # courbe du volume annuel
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(vol_annee.index, vol_annee.values, marker="o")
    ax.set_xlabel("Annee")
    ax.set_ylabel("Nombre de relevés")
    ax.set_title("Volume annuel de relevés (1990 - 08/05/2014)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("phase0_volume_annuel.png", dpi=120)
    plt.close(fig)
    print("\nFigure enregistree : phase0_volume_annuel.png")

    return {
        "jours_couverts": jours_couverts, "n_fenetre": len(fenetre),
        "moyenne_jour": len(fenetre) / jours_couverts, "moyenne_j4": moyenne_j4,
        "jours_pct": jours_pct, "mois_pct": mois_pct, "vol_annee": vol_annee,
        "max_jour": par_jour.max(), "date_max_jour": par_jour.idxmax(),
        "top10": top10, "rang_j4": j4_rangs["rang"].min(),
        "fenetre": fenetre,
    }


if __name__ == "__main__":
    telecharger()
    df = charger()
    resultats_p0 = phase0(df)
