REVIEW_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "resultado": {
            "type": "string",
            "enum": [
                "coherente",
                "posible_incoherencia",
                "evidencia_insuficiente",
            ],
        },
        "resumen": {
            "type": "string",
        },
        "informacion_canon": {
            "type": "array",
            "items": {"type": "string"},
        },
        "problemas": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "descripcion": {"type": "string"},
                    "explicacion": {"type": "string"},
                },
                "required": [
                    "descripcion",
                    "explicacion",
                ],
            },
        },
        "evidencias": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "chapter": {"type": "string"},
                    "chunk_index": {"type": "integer"},
                    "quote": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": [
                    "chapter",
                    "chunk_index",
                    "quote",
                    "description",
                ],
            },
        },
        "informacion_adicional": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "resultado",
        "resumen",
        "informacion_canon",
        "problemas",
        "evidencias",
        "informacion_adicional",
    ],
}
