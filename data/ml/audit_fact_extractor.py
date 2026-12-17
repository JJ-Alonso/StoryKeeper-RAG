from pprint import pprint
from storykeeper.fact_extractor import extract_facts

examples = [
    "Martín conserva una llave de hierro.",
    "El cuaderno negro pertenecía a Martín.",
    "El amigo de Elena apareció en la estación.",
    "Elena llegó acompañada por Martín.",
    "La tormenta comenzó el lunes por la noche.",
    "Martín ya había muerto antes de llegar a Valdemora.",
]

for sentence in examples:
    print("\nFRASE:", sentence)
    pprint(extract_facts(sentence), sort_dicts=False)
