# Prediksjon av betongens trykkfasthet

Prosjekt i MIB4105 høst 2026

Prosjektet undersøker hvordan oppbygningen av kunstige nevrale nettverk (ANN) og bayesiansk optimalisering påvirker prediksjonsnøyaktigheten for betongens trykkfasthet.

## Filer

- `betongfasthet_.py` – fullstendig Python-program.
- `Concrete_Data.xls` – datasett med 1030 betongprøver.

## Programvare og biblioteker

- Python 3.14.7
- pandas 3.1.0
- scikit-learn 1.9.1
- scikit-optimize 0.10.2
- matplotlib 3.11.2
- numpy 2.5.3
- scipy 1.18.1
- xlrd 2.0.2

## Kjøreinstruksjoner

1. Last ned Python-programmet og datasettet.
2. Plasser begge filene i samme mappe.
3. Installer nødvendige Python-biblioteker.
4. Kjør `betongfasthet_.py`.

Programmet trener og evaluerer fire ANN-modeller og genererer resultattabeller og figurer.
Figurvinduene må lukkes fortløpende for at programmet skal fortsette kjøringen.

## Datasett

Concrete Compressive Strength, I-Cheng Yeh (1998), UCI Machine Learning Repository.

https://doi.org/10.24432/C5PK67
