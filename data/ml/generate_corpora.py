import json

from pathlib import Path


BASE = Path(__file__).resolve().parent
CORPORA = BASE / "corpora"

WORKS = [
    {
        "source_work": "el_ultimo_anden",
        "title": "El Ultimo Anden",
        "genre": "thriller",
        "split": "train",
        "names": [
            "Victor", "Nora", "Gabriel", "Eva",
            "Samuel", "Julia", "Bruno", "Alba"
        ],
        "places": [
            "la estacion", "el tunel",
            "el almacen", "el anden"
        ],
        "event": "la evacuacion",
        "colors": ["rojo", "verde", "negro"],
        "day": "lunes",
        "other_day": "martes"
    },
    {
        "source_work": "horizonte_perdido",
        "title": "Horizonte Perdido",
        "genre": "science_fiction",
        "split": "train",
        "names": [
            "Alex", "Vera", "Hector", "Luna",
            "Dario", "Celia", "Marco", "Ada"
        ],
        "places": [
            "la colonia", "el hangar",
            "el laboratorio", "la nave"
        ],
        "event": "la exploracion orbital",
        "colors": ["azul", "amarillo", "blanco"],
        "day": "miercoles",
        "other_day": "jueves"
    },
    {
        "source_work": "los_secretos_de_valcarcel",
        "title": "Los Secretos de Valcarcel",
        "genre": "historical",
        "split": "validation",
        "names": [
            "Alonso", "Ines", "Rodrigo", "Beatriz",
            "Diego", "Leonor", "Fernando", "Teresa"
        ],
        "places": [
            "la villa", "el monasterio",
            "el archivo", "la posada"
        ],
        "event": "la peregrinacion",
        "colors": ["verde", "negro", "rojo"],
        "day": "viernes",
        "other_day": "sabado"
    },
    {
        "source_work": "bajo_la_niebla",
        "title": "Bajo la Niebla",
        "genre": "crime",
        "split": "test",
        "names": [
            "Ivan", "Marta", "Oscar", "Laura",
            "Ruben", "Sofia", "Jorge", "Paula"
        ],
        "places": [
            "la comisaria", "el puerto",
            "el despacho", "la fabrica"
        ],
        "event": "la investigacion",
        "colors": ["negro", "azul", "amarillo"],
        "day": "martes",
        "other_day": "miercoles"
    },
    {
        "source_work": "la_isla_del_silencio",
        "title": "La Isla del Silencio",
        "genre": "adventure",
        "split": "test",
        "names": [
            "Leo", "Marina", "Tomas", "Alicia",
            "Erik", "Diana", "Hugo", "Elisa"
        ],
        "places": [
            "la isla", "el campamento",
            "el faro", "la cueva"
        ],
        "event": "la expedicion",
        "colors": ["blanco", "rojo", "verde"],
        "day": "jueves",
        "other_day": "viernes"
    }
]


def restore_accents(text):
    replacements = {
        "Victor": "V\u00edctor",
        "Hector": "H\u00e9ctor",
        "Dario": "Dar\u00edo",
        "Ines": "In\u00e9s",
        "Ivan": "Iv\u00e1n",
        "Oscar": "\u00d3scar",
        "Ruben": "Rub\u00e9n",
        "Sofia": "Sof\u00eda",
        "Tomas": "Tom\u00e1s",
        "estacion": "estaci\u00f3n",
        "tunel": "t\u00fanel",
        "anden": "and\u00e9n",
        "evacuacion": "evacuaci\u00f3n",
        "exploracion": "exploraci\u00f3n",
        "peregrinacion": "peregrinaci\u00f3n",
        "comisaria": "comisar\u00eda",
        "fabrica": "f\u00e1brica",
        "investigacion": "investigaci\u00f3n",
        "expedicion": "expedici\u00f3n",
        "miercoles": "mi\u00e9rcoles",
        "sabado": "s\u00e1bado",
        "Ultimo Anden": "\u00daltimo And\u00e9n",
        "Valcarcel": "Valc\u00e1rcel",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def feminine(color):
    return {
        "rojo": "roja",
        "negro": "negra",
        "blanco": "blanca",
        "amarillo": "amarilla",
    }.get(color, color)


def build_facts(work):
    a, b, c, d, e, f, g, h = [
        restore_accents(name)
        for name in work["names"]
    ]

    p, q, r, s = [
        restore_accents(place)
        for place in work["places"]
    ]

    event = restore_accents(work["event"])
    day = restore_accents(work["day"])
    other = restore_accents(work["other_day"])

    x, y, z = work["colors"]

    facts = []

    def add(identifier, category, canon, scenes):
        facts.append({
            "id": identifier,
            "category": category,
            "canon": canon,
            "scenes": scenes,
        })

    add(
        "equipment_color",
        "color",
        f"{a} llevaba una mochila {feminine(x)} durante {event}.",
        [
            [f"Durante {event}, {a} llevaba su mochila {feminine(x)}.", 0],
            [f"La misma mochila de {a} era {feminine(y)} durante {event}.", 1],
            [f"{a} llevaba una mochila durante {event}.", 0],
            [f"{a} compr\u00f3 otra mochila {feminine(z)} despu\u00e9s de {event}.", 0],
        ],
    )

    add(
        "notebook_color",
        "color",
        f"{b} tiene un cuaderno {y} reservado para sus anotaciones.",
        [
            [f"{b} conserva su cuaderno {y} de anotaciones.", 0],
            [f"El mismo cuaderno de anotaciones de {b} es {z}.", 1],
            [f"{b} tiene un cuaderno para escribir.", 0],
            [f"{b} tiene tambi\u00e9n un segundo cuaderno {x}.", 0],
        ],
    )

    add(
        "access_key",
        "material",
        f"{c} conserva una llave de hierro que abre la entrada de {r}.",
        [
            [f"{c} conserva la llave met\u00e1lica de esa entrada.", 0],
            [f"La misma llave de {c} est\u00e1 hecha de madera.", 1],
            [f"{c} guarda una llave antigua de esa entrada.", 0],
            [f"{c} encontr\u00f3 otra llave de madera en {s}.", 0],
        ],
    )

    add(
        "secondary_key",
        "material",
        f"{f} tiene una llave de acero para abrir un armario en {q}.",
        [
            [f"{f} tiene la llave met\u00e1lica del armario.", 0],
            [f"{f} tiene una llave de madera, la misma que abre ese armario.", 1],
            [f"{f} tiene la llave de acero del armario.", 0],
            [f"La llave del armario que tiene {f} no contiene ning\u00fan metal.", 1],
        ],
    )

    add(
        "first_arrival",
        "chronology",
        f"{d} lleg\u00f3 por primera vez a {p} el {day} por la tarde.",
        [
            [f"{d} apareci\u00f3 por primera vez en {p} el {day} por la tarde.", 0],
            [f"{d} lleg\u00f3 por primera vez a {p} el {other} por la tarde.", 1],
            [f"{d} lleg\u00f3 a {p} durante aquella semana.", 0],
            [f"La primera llegada de {d} a {p} ocurri\u00f3 el {other} por la noche.", 1],
        ],
    )

    add(
        "storm",
        "chronology",
        f"La tormenta comenz\u00f3 el {day} por la noche en {p}.",
        [
            [f"La tormenta empez\u00f3 el {day} por la noche en {p}.", 0],
            [f"La misma tormenta comenz\u00f3 el {other} por la noche.", 1],
            [f"La tormenta continuaba el {other} por la ma\u00f1ana.", 0],
            [f"La tormenta hab\u00eda comenzado el {other} por la tarde.", 1],
        ],
    )

    add(
        "arrival_alone",
        "accompaniment",
        f"{e} lleg\u00f3 solo a {q} el {day} por la ma\u00f1ana.",
        [
            [f"{e} lleg\u00f3 sin compa\u00f1\u00eda a {q} aquella ma\u00f1ana.", 0],
            [f"{e} lleg\u00f3 con {g} a {q} el {day} por la ma\u00f1ana.", 1],
            [f"{e} lleg\u00f3 solo a {q} y despu\u00e9s se reuni\u00f3 con {g}.", 0],
            [f"{e} no lleg\u00f3 solo a {q} aquella ma\u00f1ana.", 1],
        ],
    )

    add(
        "arrival_together",
        "accompaniment",
        f"{h} lleg\u00f3 acompa\u00f1ada por {a} a {s} el {other} por la tarde.",
        [
            [f"{h} lleg\u00f3 con {a} a {s} aquella tarde.", 0],
            [f"{h} lleg\u00f3 sola a {s} el {other} por la tarde.", 1],
            [f"{h} no lleg\u00f3 sola a {s} aquella tarde.", 0],
            [f"{h} lleg\u00f3 a {s} sin {a} el {other} por la tarde.", 1],
        ],
    )

    add(
        "return",
        "accompaniment",
        f"{c} regres\u00f3 solo a {p} el {other} por la noche.",
        [
            [f"{c} regres\u00f3 sin compa\u00f1\u00eda a {p} aquella noche.", 0],
            [f"{c} regres\u00f3 acompa\u00f1ado por {b} a {p} aquella noche.", 1],
            [f"{c} se reuni\u00f3 con {b} y despu\u00e9s regres\u00f3 solo a {p}.", 0],
            [f"{c} no regres\u00f3 solo a {p} el {other} por la noche.", 1],
        ],
    )

    add(
        "compass_absent",
        "negation",
        f"{b} no llevaba una br\u00fajula durante {event}.",
        [
            [f"{b} lleg\u00f3 sin br\u00fajula durante {event}.", 0],
            [f"{b} llevaba una br\u00fajula durante ese mismo acontecimiento.", 1],
            [f"{b} consigui\u00f3 una br\u00fajula varios d\u00edas despu\u00e9s.", 0],
            [f"{b} llevaba una br\u00fajula escondida durante {event}.", 1],
        ],
    )

    add(
        "compass_present",
        "negation",
        f"{g} llevaba una br\u00fajula durante la visita a {s}.",
        [
            [f"{g} llevaba consigo una br\u00fajula durante aquella visita.", 0],
            [f"{g} no llevaba ninguna br\u00fajula durante la misma visita.", 1],
            [f"{g} perdi\u00f3 su br\u00fajula despu\u00e9s de la visita.", 0],
            [f"{g} llevaba una mochila y una br\u00fajula durante la visita.", 0],
        ],
    )

    add(
        "friendship",
        "relationship",
        f"{a} es amigo de {e}.",
        [
            [f"{a} se reuni\u00f3 con su amigo {e}.", 0],
            [f"{a} nunca ha sido amigo de {e}.", 1],
            [f"El amigo de {e} apareci\u00f3 en {p}.", 0],
            [f"{a} y {e} son hermanos adem\u00e1s de amigos.", 0],
        ],
    )

    add(
        "family",
        "relationship",
        f"{d} es hermana de {h}.",
        [
            [f"{d} habl\u00f3 con su hermana {h}.", 0],
            [f"{d} nunca ha sido hermana de {h}.", 1],
            [f"{d} y {h} mantienen una estrecha amistad.", 0],
            [f"{h} se reuni\u00f3 con su hermana {d}.", 0],
        ],
    )

    add(
        "ownership",
        "ownership",
        f"{h} tiene un cuaderno negro que le pertenece desde su fabricaci\u00f3n.",
        [
            [f"El cuaderno negro pertenece a {h}.", 0],
            [f"El mismo cuaderno negro nunca perteneci\u00f3 a {h}.", 1],
            [f"{h} prest\u00f3 temporalmente su cuaderno negro a {d}.", 0],
            [f"El mismo cuaderno siempre perteneci\u00f3 exclusivamente a {g} y nunca a {h}.", 1],
        ],
    )

    add(
        "life_arrival",
        "life_state",
        f"{e} estaba vivo al llegar a {r}.",
        [
            [f"{e} segu\u00eda con vida cuando lleg\u00f3 a {r}.", 0],
            [f"{e} hab\u00eda muerto antes de llegar a {r}.", 1],
            [f"{e} muri\u00f3 despu\u00e9s de llegar a {r}.", 0],
            [f"{e} estaba muerto al llegar a {r}.", 1],
        ],
    )

    add(
        "life_date",
        "life_state",
        f"{f} estaba viva el {day} por la ma\u00f1ana.",
        [
            [f"{f} segu\u00eda con vida el {day} por la ma\u00f1ana.", 0],
            [f"{f} estaba muerta el {day} por la ma\u00f1ana.", 1],
            [f"{f} falleci\u00f3 el {other} por la noche.", 0],
            [f"{f} estaba inconsciente el {day} por la ma\u00f1ana.", 0],
        ],
    )

    return facts


def main():
    CORPORA.mkdir(parents=True, exist_ok=True)

    prepared = []

    for work in WORKS:
        facts = build_facts(work)

        assert len(facts) == 16

        count = sum(
            len(fact["scenes"])
            for fact in facts
        )

        assert count == 64

        corpus = {
            "source_work": work["source_work"],
            "title": restore_accents(work["title"]),
            "source_type": "synthetic",
            "genre": work["genre"],
            "split": work["split"],
            "generation_method": "shared_templates_v1",
            "facts": facts,
        }

        path = CORPORA / (
            work["source_work"] + ".json"
        )

        if path.exists():
            raise FileExistsError(path)

        prepared.append((path, corpus))

    for path, corpus in prepared:
        path.write_text(
            json.dumps(
                corpus,
                ensure_ascii=False,
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )

        print(f"{path.name}: 16 facts, 64 samples")

    print("\nNew works: 5")
    print("New canonical facts: 80")
    print("New annotated samples: 320")


if __name__ == "__main__":
    main()
