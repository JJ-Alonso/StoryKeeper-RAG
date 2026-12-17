from pprint import pprint
from storykeeper.fact_extractor import extract_facts
from storykeeper.feature_extractor import extract_features

scene = "El amigo de Elena apareció en la estación."

canon = (
    "Martín es el amigo de Elena. "
    "Martín apareció en la estación."
)

print("HECHOS DE LA ESCENA:")
pprint(extract_facts(scene), sort_dicts=False)

print("\nHECHOS DEL CANON:")
pprint(extract_facts(canon), sort_dicts=False)

print("\nCARACTERÍSTICAS:")
pprint(
    extract_features(
        scene,
        [{"text": canon, "distance": 0.2}],
    ),
    sort_dicts=False,
)
