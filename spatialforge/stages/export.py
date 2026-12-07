"""Final SFT conversion; validate geometry again after normalization."""
from ..core import Reject, fmt_box, normalize_box


class Export:
    def __init__(self, context, options):
        pass

    def __call__(self, row):
        if row.get("verification", {}).get("passed") is not True:
            raise Reject("unverified_sample_cannot_be_exported")
        width, height = row["meta"]["width"], row["meta"]["height"]
        for obj in row["objects"]:
            normalize_box(obj["bbox"], width, height)
        answer = row["answer"]
        if row["answer_kind"] == "bbox":
            answer = fmt_box(answer)
        elif row["answer_kind"] == "ranking":
            answer = ", ".join(answer)
        else:
            answer = str(answer)
        return [{
            "id": row["id"], "image_id": row["image_id"], "type": row["task"], "source": row.get("source"),
            "messages": [{"role": "user", "content": "<image>\n" + row["question"]},
                         {"role": "assistant", "content": answer}],
            "images": [row["image"]], "meta": row["meta"],
            "audit": {"objects": row["objects"], "generation": row["generation"], "verification": row["verification"]},
        }]
