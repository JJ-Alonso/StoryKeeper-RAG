from storykeeper.feature_extractor import extract_features

examples = [
    (
        "MISMO ESTADO",
        "Mart\u00edn estaba vivo.",
        "Mart\u00edn segu\u00eda con vida.",
        1.0, None,
    ),
    (
        "ESTADOS OPUESTOS SIN FECHA",
        "Mart\u00edn estaba vivo.",
        "Mart\u00edn estaba muerto.",
        None, None,
    ),
    (
        "EVOLUCION VALIDA",
        "Mart\u00edn estaba vivo el lunes por la tarde.",
        "Mart\u00edn muri\u00f3 el martes por la tarde.",
        None, None,
    ),
    (
        "ESTADOS OPUESTOS EN EL MISMO PERIODO",
        "Mart\u00edn estaba vivo el lunes por la tarde.",
        "Mart\u00edn estaba muerto el lunes por la tarde.",
        0.0, 0,
    ),
    (
        "MUERTE ANTES DE LA LLEGADA",
        "Mart\u00edn estaba vivo al llegar a Valdemora.",
        "Mart\u00edn ya hab\u00eda muerto antes de llegar a Valdemora.",
        0.0, 1,
    ),
    (
        "ESTADOS EQUIVALENTES",
        "Mart\u00edn estaba vivo al llegar a Valdemora.",
        "Mart\u00edn segu\u00eda con vida cuando lleg\u00f3 a Valdemora.",
        1.0, None,
    ),
    (
        "PERSONAJES DIFERENTES",
        "Mart\u00edn estaba vivo.",
        "Elena estaba muerta.",
        None, None,
    ),
    (
        "ESTADO NO DETERMINADO",
        "Mart\u00edn estaba vivo.",
        "Mart\u00edn estaba inconsciente.",
        None, None,
    ),
    (
        "MUERTE DESPUES DE LA LLEGADA",
        "Mart\u00edn estaba vivo al llegar a Valdemora.",
        "Mart\u00edn muri\u00f3 despu\u00e9s de llegar a Valdemora.",
        None, None,
    ),
    (
        "DESTINOS DIFERENTES",
        "Mart\u00edn estaba vivo al llegar a Valdemora.",
        "Mart\u00edn muri\u00f3 antes de llegar a Madrid.",
        None, None,
    ),
    (
        "ESTADOS ANTERIORES A LA LLEGADA",
        "Mart\u00edn estaba vivo antes de llegar a Valdemora.",
        "Mart\u00edn muri\u00f3 antes de llegar a Valdemora.",
        None, None,
    ),
    (
        "CONFLICTO VITAL INVERSO",
        "Mart\u00edn muri\u00f3 antes de llegar a Valdemora.",
        "Mart\u00edn estaba vivo al llegar a Valdemora.",
        0.0, 1,
    ),
]

passed = 0

for name, canon, scene, expected_value, expected_time in examples:
    result = extract_features(
        scene,
        [{"text": canon, "distance": 0.2}],
    )

    actual_value = result["value_similarity"]
    actual_time = result["temporal_conflict"]

    correct = (
        actual_value == expected_value
        and actual_time == expected_time
    )

    passed += int(correct)

    print(f"\n{name}")
    print(
        f"  Similitud: {actual_value} "
        f"| Esperado: {expected_value}"
    )
    print(
        f"  Temporal: {actual_time} "
        f"| Esperado: {expected_time}"
    )
    print("  Resultado:", "OK" if correct else "ERROR")

print(f"\nComprobaciones superadas: {passed}/{len(examples)}")

if passed != len(examples):
    raise SystemExit(1)
