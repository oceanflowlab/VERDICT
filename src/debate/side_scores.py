"""Equal-weight perspective scores for a single disputed clip."""

def perspective_count(args):
    return 2 + int(not args.skip_a2n2) + int(not args.skip_dim4_tc)


def update_side_scores(log, count):
    if log.get("debate_skipped"):
        # The short-clip policy supplies one affirmative vote.
        affirmative, negative = 1.0, 0.0
    else:
        grouped = {"affirmative": {}, "negative": {}}
        for score in log.get("evidence_scores", []):
            perspective = score.get("evidence_type") or score["evidence_id"]
            grouped[score["side"]].setdefault(perspective, []).append(float(score["score"]))
        affirmative, negative = (
            sum(sum(values) / len(values) for values in side.values())
            for side in grouped.values()
        )
    log["affirmative_score"] = affirmative / count
    log["negative_score"] = negative / count
    log["include_region"] = affirmative > negative
    if not log.get("error"):
        log["winner"] = "affirmative_include" if affirmative > negative else "negative_exclude"
    return log
