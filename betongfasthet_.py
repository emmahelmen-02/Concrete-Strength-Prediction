
# KI-prosjekt: Prediksjon av betongens trykkfasthet
# Sammenligning av ANN-modeller og bayesiansk optimalisering


# Del 1: Importere og undersøke datasettet

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

from skopt import BayesSearchCV
from skopt.space import Categorical, Real


# Finner Excel-filen i samme mappe som Python-filen
mappe = Path(__file__).parent
fil = mappe / "Concrete_Data.xls"

# Leser datasettet
data = pd.read_excel(fil)

# Deler dataene i inngangsvariabler og resultat
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Viser de fem første betongprøvene
print("De fem første radene:")
print(data.head())

# Informasjon om datasettet
print("\nAntall betongprøver:", len(data))
print("Antall inngangsvariabler:", X.shape[1])

# Sjekker om det mangler verdier
print("\nManglende verdier:")
print(data.isnull().sum())

# Viser de fem første målingene av trykkfasthet
print("\nTrykkfasthet (MPa):")
print(y.head())


# Del 2: Dele og standardisere dataene

# Deler dataene i 80 % trening og 20 % testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardiserer inngangsvariablene
scaler = StandardScaler()

X_train_skalert = scaler.fit_transform(X_train)
X_test_skalert = scaler.transform(X_test)


# Del 3: Lage og sammenligne tre ANN-modeller

# ANN 1: Ett skjult lag med 10 nevroner
modell1 = MLPRegressor(
    hidden_layer_sizes=(10,),
    max_iter=3000,
    random_state=42
)

# ANN 2: Ett skjult lag med 50 nevroner
modell2 = MLPRegressor(
    hidden_layer_sizes=(50,),
    max_iter=3000,
    random_state=42
)

# ANN 3: To skjulte lag med 50 og 20 nevroner
modell3 = MLPRegressor(
    hidden_layer_sizes=(50, 20),
    max_iter=3000,
    random_state=42
)

# Samler modellene
modeller = {
    "ANN 1": modell1,
    "ANN 2": modell2,
    "ANN 3": modell3
}

# Lagrer resultater og prediksjoner
resultater = {}
prediksjoner = {}

print("\nSAMMENLIGNING AV ANN-MODELLER")

# Trener og tester alle tre modellene
for navn, modell in modeller.items():

    modell.fit(X_train_skalert, y_train)

    prediksjon = modell.predict(X_test_skalert)

    mae = mean_absolute_error(y_test, prediksjon)
    r2 = r2_score(y_test, prediksjon)

    resultater[navn] = {
        "MAE": mae,
        "R2": r2
    }

    prediksjoner[navn] = prediksjon

    print("\n" + navn)
    print("MAE:", round(mae, 2), "MPa")
    print("R²:", round(r2, 3))


# Del 4: Bayesiansk optimalisering av ANN 4

# Lager en modellklasse som gjør det mulig å
# bruke ulike ANN-arkitekturer i BayesSearchCV.
class ANNMedArkitektur(BaseEstimator, RegressorMixin):

    def __init__(self, arkitektur="50", alpha=0.0001):
        self.arkitektur = arkitektur
        self.alpha = alpha

    def fit(self, X, y):

        # Gjør tekst om til en tuppel med lagstørrelser
        lag = tuple(
            int(tall) for tall in self.arkitektur.split(",")
        )

        # Oppretter ANN med valgte hyperparametere
        self.modell_ = MLPRegressor(
            hidden_layer_sizes=lag,
            alpha=self.alpha,
            max_iter=3000,
            random_state=42
        )

        # Trener modellen
        self.modell_.fit(X, y)

        return self

    def predict(self, X):
        return self.modell_.predict(X)


print("\nSTARTER BAYESIANSK OPTIMALISERING")

# Pipeline sørger for riktig standardisering
# innenfor hver kryssvalideringsrunde.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("ann", ANNMedArkitektur())
])

# Arkitekturer som skal undersøkes
# Tekst brukes for å unngå feil med tupler.
arkitekturer = [
    "10",
    "20",
    "30",
    "50",
    "70",
    "100",
    "20,10",
    "30,10",
    "50,20",
    "70,30",
    "100,50"
]

# Definerer søkeområdet
sokeomrade = {
    "ann__arkitektur": Categorical(arkitekturer),
    "ann__alpha": Real(
        0.00001,
        0.1,
        prior="log-uniform"
    )
}

# Oppretter bayesiansk optimalisering
optimalisering = BayesSearchCV(
    estimator=pipeline,
    search_spaces=sokeomrade,
    n_iter=15,
    cv=3,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1,
    refit=True
)

# Gjennomfører optimaliseringen på treningsdataene
optimalisering.fit(X_train, y_train)

# Viser de beste hyperparameterne
print("\nBESTE HYPERPARAMETERE")
print(optimalisering.best_params_)

# Viser beste MAE fra kryssvalideringen
print(
    "\nBeste MAE fra kryssvalidering:",
    round(-optimalisering.best_score_, 2),
    "MPa"
)

# Henter den beste ANN-modellen
modell4 = optimalisering.best_estimator_

# Tester ANN 4 på testdataene
y_pred4 = modell4.predict(X_test)

# Beregner MAE og R²
mae4 = mean_absolute_error(y_test, y_pred4)
r2_4 = r2_score(y_test, y_pred4)

# Lagrer resultatene
resultater["ANN 4"] = {
    "MAE": mae4,
    "R2": r2_4
}

prediksjoner["ANN 4"] = y_pred4

# Skriver ut resultatene
print("\nRESULTATER FOR ANN 4")
print("MAE:", round(mae4, 2), "MPa")
print("R²:", round(r2_4, 3))


# Del 5: Sammenligne alle fire ANN-modellene

print("\nSAMLET RESULTATTABELL")

# Lager en tabell med resultatene
resultattabell = pd.DataFrame(resultater).T

print(resultattabell.round(3))

# Lagrer tabellen som CSV-fil
resultattabell.to_csv(
    mappe / "ANN_resultater.csv",
    index_label="Modell"
)


# Del 6: Lage stolpediagram med MAE

# Navn på modellene
navn = list(resultater.keys())

# Henter MAE automatisk fra resultatene
mae_verdier = [
    resultater[modell]["MAE"]
    for modell in navn
]

# Lager stolpediagram
plt.figure(figsize=(8, 5))

plt.bar(
    navn,
    mae_verdier,
    color=["skyblue", "steelblue", "royalblue", "seagreen"]
)

plt.ylabel("MAE (MPa)")
plt.xlabel("ANN-modell")
plt.title("Sammenligning av ANN-modellenes prediksjonsfeil")

# Skriver verdiene over søylene
for i, verdi in enumerate(mae_verdier):
    plt.text(
        i,
        verdi + 0.05,
        f"{verdi:.2f}",
        ha="center"
    )

plt.ylim(0, max(mae_verdier) * 1.2)
plt.tight_layout()

# Lagrer figuren
plt.savefig(
    mappe / "ANN_sammenligning.png",
    dpi=300
)

plt.show()


# Del 7: Faktisk mot predikert trykkfasthet

# Finner felles aksegrenser for alle modellene
min_verdi = min(
    y_test.min(),
    min(p.min() for p in prediksjoner.values())
)

max_verdi = max(
    y_test.max(),
    max(p.max() for p in prediksjoner.values())
)

# Lager fire diagrammer i én samlet figur
fig, akser = plt.subplots(2, 2, figsize=(8, 8))

for akse, (navn, prediksjon) in zip(
    akser.flat, prediksjoner.items()
):

    akse.scatter(
        y_test,
        prediksjon,
        alpha=0.6,
        color="steelblue",
        s=20
    )

    akse.plot(
        [min_verdi, max_verdi],
        [min_verdi, max_verdi],
        "r--",
        label="Perfekt prediksjon"
    )

    akse.set_xlim(min_verdi, max_verdi)
    akse.set_ylim(min_verdi, max_verdi)
    akse.set_aspect("equal")

    akse.set_xlabel("Faktisk trykkfasthet (MPa)")
    akse.set_ylabel("Predikert trykkfasthet (MPa)")
    akse.set_title(navn)
    akse.legend(loc="upper left")
    akse.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    mappe / "ANN_prediksjoner_alle.png",
    dpi=300
)

plt.show()


# Del 8: Undersøkelse av overtilpasning

print("\nSAMMENLIGNING AV TRENINGSFEIL OG TESTFEIL")

overtilpasning = {}

# Beregner treningsfeil og testfeil for ANN 1-3
for navn, modell in modeller.items():

    pred_trening = modell.predict(X_train_skalert)

    mae_trening = mean_absolute_error(y_train, pred_trening)
    mae_test = resultater[navn]["MAE"]

    overtilpasning[navn] = {
        "MAE trening": mae_trening,
        "MAE test": mae_test,
        "Forskjell": mae_test - mae_trening
    }

# Beregner treningsfeil og testfeil for ANN 4
pred_trening4 = modell4.predict(X_train)

mae_trening4 = mean_absolute_error(y_train, pred_trening4)

overtilpasning["ANN 4"] = {
    "MAE trening": mae_trening4,
    "MAE test": mae4,
    "Forskjell": mae4 - mae_trening4
}

# Presenterer resultatene i en tabell
tabell_overtilpasning = pd.DataFrame(overtilpasning).T

print(tabell_overtilpasning.round(3))


# Del 9: Visualisering av treningsfeil og testfeil

tabell_overtilpasning[
    ["MAE trening", "MAE test"]
].plot(
    kind="bar",
    figsize=(8, 5),
    color=["steelblue", "seagreen"],
    rot=0
)

plt.xlabel("ANN-modell")
plt.ylabel("MAE (MPa)")
plt.title("Sammenligning av treningsfeil og testfeil")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    mappe / "ANN_overtilpasning.png",
    dpi=300
)

plt.show()


# Del 10: Tapskurver for ANN 1-4

print("\nSAMMENLIGNING AV ANTALL EPOKER OG ENDELIG TAP")

# Samler de fire ferdig trente nettverkene
alle_modeller = {
    "ANN 1": modell1,
    "ANN 2": modell2,
    "ANN 3": modell3,
    "ANN 4": modell4.named_steps["ann"].modell_
}

plt.figure(figsize=(9, 5))

# Henter tapskurven fra hver modell
for navn, modell in alle_modeller.items():
    plt.plot(
        range(1, len(modell.loss_curve_) + 1),
        modell.loss_curve_,
        label=navn
    )

    print(
        navn,
        "- Antall epoker:", modell.n_iter_,
        "- Endelig tap:", round(modell.loss_, 3)
    )

plt.xlabel("Antall epoker")
plt.ylabel("Tap")
plt.title("Utvikling av tapsfunksjonen for ANN 1-4")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    mappe / "ANN_tapskurver.png",
    dpi=300
)

plt.show()


# Del 11: Konvergensdiagram for bayesiansk optimalisering

print("\nUTVIKLING AV BAYESIANSK OPTIMALISERING")

# Henter MAE fra hver iterasjon
mae_iterasjoner = -optimalisering.cv_results_["mean_test_score"]

# Finner beste MAE oppnådd frem til hver iterasjon
beste_mae = [
    min(mae_iterasjoner[:i + 1])
    for i in range(len(mae_iterasjoner))
]

iterasjoner = range(1, len(mae_iterasjoner) + 1)

plt.figure(figsize=(9, 5))

# MAE for hver undersøkte kombinasjon
plt.plot(
    iterasjoner,
    mae_iterasjoner,
    "o--",
    color="steelblue",
    label="MAE per iterasjon"
)

# Beste MAE oppnådd så langt
plt.step(
    iterasjoner,
    beste_mae,
    where="post",
    color="seagreen",
    linewidth=2,
    label="Beste MAE så langt"
)

# Skiller tilfeldig og bayesiansk styrt søk
plt.axvline(
    x=10.5,
    color="gray",
    linestyle="--",
    label="Overgang til bayesiansk styrt søk"
)

plt.xlabel("Iterasjon")
plt.ylabel("MAE fra kryssvalidering (MPa)")
plt.title("Utvikling av bayesiansk optimalisering")
plt.xticks(list(iterasjoner))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    mappe / "ANN_bayes_konvergens.png",
    dpi=300
)

# Skriver ut resultatene fra hver iterasjon
for i, verdi in enumerate(mae_iterasjoner, start=1):
    print("Iterasjon", i, "- MAE:", round(verdi, 3), "MPa")

print(
    "Beste MAE etter 10 iterasjoner:",
    round(beste_mae[9], 3), "MPa"
)

print(
    "Beste MAE etter 15 iterasjoner:",
    round(beste_mae[-1], 3), "MPa"
)

plt.show()


# Del 12: Visualisering av nettverksarkitekturene

fig, akser = plt.subplots(2, 2, figsize=(10, 7))

for akse, (navn, modell) in zip(
    akser.flat, alle_modeller.items()
):

    lag = [8] + list(modell.hidden_layer_sizes) + [1]

    posisjoner = []

    # Bestemmer plasseringen av nevronene
    for i, antall in enumerate(lag):
        vist_antall = min(antall, 6)

        y = [
            j - (vist_antall - 1) / 2
            for j in range(vist_antall)
        ]

        posisjoner.append(y)

    # Tegner forbindelsene mellom lagene
    for i in range(len(lag) - 1):
        for y1 in posisjoner[i]:
            for y2 in posisjoner[i + 1]:
                akse.plot(
                    [i, i + 1],
                    [y1, y2],
                    color="gray",
                    alpha=0.25,
                    linewidth=0.7
                )

    # Tegner nevronene
    for i, antall in enumerate(lag):

        if i == 0:
            farge = "gray"
        elif i == len(lag) - 1:
            farge = "seagreen"
        else:
            farge = "steelblue"

        akse.scatter(
            [i] * len(posisjoner[i]),
            posisjoner[i],
            s=100,
            color=farge,
            zorder=3
        )

        akse.text(
            i, -3.4,
            str(antall),
            ha="center",
            fontsize=11
        )

    akse.set_title(navn)
    akse.set_ylim(-4, 3.5)
    akse.axis("off")

plt.tight_layout()

plt.savefig(
    mappe / "ANN_arkitekturer.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nFERDIG")