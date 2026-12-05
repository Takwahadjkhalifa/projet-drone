# main.py : point d'entrée du projet (Mohamed)
#   python main.py        -> lance l'interface Streamlit
#   python main.py test   -> teste les modules sans Streamlit
import subprocess
import sys


def run_app():
    """Lance l'application Streamlit."""
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


def test_modules():
    """Test rapide en ligne de commande : données -> calculs -> demi-tour."""
    import numpy as np
    from data_loader import extraire_mission, get_df_mission, liste_missions, pas_mesure
    from calculator import calculer_etat_mission

    print("🔄 Chargement des données...")
    df = get_df_mission()
    missions = liste_missions(df)
    print(f"✅ {len(df)} lignes, {len(missions)} mission(s)")

    df_m = extraire_mission(df, missions[0])
    pas = pas_mesure(df_m)
    print(f"   Mission {missions[0]} : {len(df_m)} mesures, 1 toutes les {pas} s")

    # Puissance constante pour tester le moteur sans IA : 360 W -> demi-tour attendu à 500 s
    print("🧮 Calculs (Fadhel + Takwa) en cours...")
    res = calculer_etat_mission(np.full(len(df_m), 360.0), pas_s=pas)
    print(f"   Énergie sur {res['temps'][-1]} s : {res['energie_totale_wh']:.2f} Wh (attendu 180.00)")
    print(f"   Demi-tour : {res['instant_retour']:.1f} s (attendu 500.0)")
    assert abs(res["instant_retour"] - 500.0) < 1.0
    print("✅ Tests réussis !")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_modules()
    else:
        run_app()
