import random

from scripts.prepare_quantitative import groups, problem
from scripts.push_choice_eval import build_worker


def test_balanced_group_answers():
    stream = groups(random.Random(43))
    for _ in range(256):
        group = next(stream)
        assert len({q for q, _, _ in group}) == 4
        assert len({fmt for _, fmt, _ in group}) == 1
        assert len({value for _, _, value in group}) == 4
        assert all(value > 0 for _, _, value in group)


def test_quantitative_targets():
    expected = [11, 8, 24, 8, 11, 8, 24, 22, 24, 483, 8, 20, 11, 8, 16, 8]
    for kind, answer in enumerate(expected):
        _, fmt, target = problem(kind, "Ana", "pins", 8, 3, 5)
        assert target == answer
        assert str(answer) in fmt.format(target)


def test_continuation_workers_compile():
    for mode in (True, "quant"):
        compile(build_worker(manifests=["digest"], continuation=mode), "evaluate.py", "exec")
