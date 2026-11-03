def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index:
        return None
    positions = [(pos, word) for word, spots in inverted_index.items() for pos in spots]
    return " ".join(word for _, word in sorted(positions))


def has_abstract(record: dict) -> bool:
    return bool(record.get("abstract_inverted_index"))
