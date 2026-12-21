"""Day benchmark: the pieces that carry results between machines and the report's own numbers (synthetic, CPU)."""
import tarfile

import networkx as nx
import numpy as np
import pytest

pytestmark = pytest.mark.fast


def test_saved_reference_round_trips_exactly(tmp_path):
    from eval.day_bench.day_landscape import csd_reader, load_reference, save_reference
    from eval.day_bench.p1_ingest import Molecule, make_reference
    z = np.array([8, 1, 1])
    pos = np.array([[0.1, 1 / 3, 0.0], [0.96, 0.0, 1e-17], [-0.24, 0.93, 0.0]])
    g = nx.Graph()
    for i, zi in enumerate(z):
        g.add_node(i, z=int(zi))
    g.add_edges_from([(0, 1), (0, 2)])
    ref = make_reference(Molecule(z=z, pos=pos, graph=g), smiles='O')
    save_reference(ref, tmp_path / 'w.json')
    spec = f'saved:{tmp_path / "w.json"}'
    assert csd_reader(spec) is None
    got = load_reference('WATER', spec, None)
    assert np.array_equal(got.mol.pos, pos) and np.array_equal(got.mol.z, z)
    assert got.automorphisms == ref.automorphisms and len(got.automorphisms) == 2
    assert dict(got.mol.graph.nodes(data='z')) == {0: 8, 1: 1, 2: 1} and got.smiles == 'O'


def _scores(path, folder, labels, shift=0.0):
    n = len(labels)
    np.savez(path, D=np.arange(2.0 * n).reshape(n, 2) + shift, D_ref=np.array([[0.0, 1.0], [1.0, 0.0]]),
             label=np.array(labels), folder=np.array([f'{s}_refined' for s in labels]), depth=np.zeros(n, int),
             fname=np.array([f'{i}.extxyz' for i in range(n)]), rebuild_residual=np.zeros(n),
             path=np.array([f'{folder}/abc/{s}_refined/depth_0/{i}.extxyz' for i, s in enumerate(labels)]),
             ref_file=np.array(['a', 'b']), ref_path=np.array([f'{folder}/abc/ref_all/{k}' for k in 'ab']),
             dropped_kind=np.array([], str), dropped_label=np.array([], str), dropped_depth=np.array([], int),
             dropped_path=np.array([], str), dropped_residual=np.array([]), dropped_why=np.array([], str),
             drop_count_label=np.array(sorted(set(labels))), drop_count_depth=np.zeros(len(set(labels)), int),
             drop_count=np.zeros(len(set(labels)), int), drop_count_of=np.ones(len(set(labels)), int))


def test_merge_back_adds_samplers_and_keeps_the_old_file(tmp_path):
    from eval.day_bench.relax_score_cluster.merge_back import FIRST, TAG, bring
    run, job = tmp_path / 'run', tmp_path / 'job'
    (run / 'abc' / 'mcf_refined').mkdir(parents=True)
    (run / 'abc' / 'mcf_refined' / 'refine_exp6_tuned.csv').write_text('local')
    for s in ('mcf', 'sala'):
        (job / 'abc' / f'{s}_refined').mkdir(parents=True)
        (job / 'abc' / f'{s}_refined' / 'refine_exp6_tuned.csv').write_text('cluster')
    _scores(run / 'abc' / 'score_all.npz', 'old', ['long_ctl', 'random'])
    _scores(job / 'abc' / 'score_new.npz', '/scratch/job_7', ['mcf', 'sala'], shift=100)
    with tarfile.open(tmp_path / 'abc.tar.gz', 'w:gz') as tar:
        tar.add(job / 'abc', 'abc')
    r = run.as_posix()
    assert 'merged' in bring(str(tmp_path / 'abc.tar.gz'), r)
    with np.load(run / 'abc' / 'score_all.npz') as f:
        z = dict(f)
    assert z['label'].tolist() == ['long_ctl', 'random', 'mcf', 'sala']
    assert z['D'][2, 0] == 100 and z['path'][3] == f'{r}/abc/sala_refined/depth_0/1.extxyz'
    assert (run / 'abc' / 'mcf_refined' / 'refine_exp6_tuned.csv').read_text() == 'local'
    assert (run / 'abc' / 'sala_refined' / 'refine_exp6_tuned.csv').read_text() == 'cluster'
    assert np.load(run / 'abc' / 'score_history' / TAG.format(FIRST))['label'].tolist() == ['long_ctl', 'random']
    assert 'already merged' in bring(str(tmp_path / 'abc.tar.gz'), r)
    assert 'merged' in bring(str(tmp_path / 'abc.tar.gz'), r, tag='again')  # another batch of results
    assert np.load(run / 'abc' / 'score_all.npz')['label'].tolist() == ['long_ctl', 'random', 'mcf', 'sala']


def test_space_group_move_classes():
    from eval.day_bench.sg_moves import category, relation
    one, inv, two = (1,), (-1,), (2,)
    assert relation({one, inv}, {one}) == 'loss' and relation({one}, {one, inv}) == 'gain'
    assert relation({one, inv}, {one, two}) == 'unrelated' and relation(None, {one}) == 'undetected'
    assert category(15, {15}, {14}) == 'genuine' and category(14, {15}, {14}) == 'label only'
    assert category(2, {15}, {14}) == 'near match'
    assert category(33, {15}, {14, 33}) == 'genuine'  # the group the mode's member relaxes to, itself outside the four


def test_level_shares_follow_csd_when_levels_are_flat():
    from eval.day_bench.zsg_levels import shares, total_variation
    b = np.array([0.2, 0.5, 0.3])
    model, day = shares(np.array([[1.0, 5.0, 9.0], [2.0, 6.0, 10.0]]), np.array([[0.0, 0.0, -np.inf]] * 2), b)
    assert np.allclose(model, b)  # a constant per molecule and per group carries no preference
    assert np.allclose(day, [0.5, 0.5, 0.0]) and np.allclose(total_variation(model, day), 0.3)


def test_toy_figure_shows_what_its_caption_says():
    from eval.day_bench.report_pdf import TOY_WINDOW, toy_landscape
    _, _, x, e, lab, ok = toy_landscape()
    assert ok.sum() == 3 and (~ok).sum() == 3
    assert sorted(np.bincount(lab)) == [1, 1, 1, 1, 1, 2]  # one merged pair
    assert all((e[lab == m].min() <= TOY_WINDOW) == ok[m] for m in range(len(ok)))


def test_coverage_score_is_one_for_the_ideal_sampler_and_never_counts_a_draw_twice():
    from eval.day_bench.report_stats import allocate, nearest_only, overlap, score, wasserstein
    rng = np.random.default_rng(0)
    K = 40
    ideal = np.eye(K, dtype=bool)[rng.integers(K, size=20000)]
    assert score(ideal, 100) == pytest.approx(100, abs=1)
    curve = [score(ideal, n) for n in (1, 10, 50, 100)]
    assert curve == sorted(curve) and curve[0] < 5  # rises with the number of draws
    half = ideal.copy()
    half[::2] = False  # every other draw finds nothing
    assert score(half, 1, target=1) == pytest.approx(50)
    assert np.isnan(score(ideal[:50], 100))
    z = dict(label=np.array(['a', 'a']), depth=np.array([500, 500]), fname=np.array(['x', 'y']),
             D=np.array([[0.9, 0.2, 0.5], [9.0, 9.0, 0.1]]))
    both = np.array([[True, True], [False, True]])  # minima 0 and 1 make mode 0, minimum 2 mode 1
    assert nearest_only(both, z, [{'file': 'x'}, {'file': 'y'}], 'a', 500, np.array([0, 0, 1])).tolist() == [
        [True, False], [False, True]]
    R = np.array([[0.0, 30.0], [30.0, 0.0]])  # two well separated minima
    assert overlap(R, R) == pytest.approx(100)
    assert overlap(R[:1], R) == pytest.approx(50)  # all draws on one of the two
    assert overlap(R + 50, R) == pytest.approx(0)
    assert allocate([0.5, 0.3, 0.2], 7).sum() == 7
    assert wasserstein(np.array([[0.0, 2.0], [2.0, 0.0]])) == pytest.approx(0.0)
    assert wasserstein(np.array([[0.0, 2.0], [0.0, 2.0]])) == pytest.approx(1.0)


def test_merging_keeps_only_the_minima_both_machines_rebuilt():
    from eval.day_bench.relax_score_cluster.merge_back import common_minima
    z = lambda names: dict(ref_file=np.array(names), ref_e=np.arange(len(names)), D=np.arange(2 * len(names)).reshape(2, -1),  # noqa: E731
                           D_ref=np.zeros((len(names),) * 2), label=np.array(['x', 'y']))
    old, new, apart = common_minima(z(['a', 'b', 'c']), z(['a', 'c']))
    assert apart == ['b'] and old['ref_file'].tolist() == new['ref_file'].tolist() == ['a', 'c']
    assert old['D'].tolist() == [[0, 2], [3, 5]] and old['D_ref'].shape == (2, 2) and old['label'].tolist() == ['x', 'y']
    with pytest.raises(SystemExit):
        common_minima(z(list('abcd')), z(['a']))


def test_recall_is_the_expected_share_of_modes_over_random_subsets():
    from eval.day_bench.recall import recall
    rng = np.random.default_rng(0)
    found = rng.random((40, 7)) < 0.06
    found[:, 0] = False  # a mode nobody finds
    draws = [100 * found[rng.permutation(40)[:15]].any(0).mean() for _ in range(4000)]
    assert recall(found, 15) == pytest.approx(np.mean(draws), abs=0.6)
    assert recall(found, 40) == pytest.approx(100 * found.any(0).mean())
    assert recall(found, 500) == recall(found, 40) and np.isnan(recall(found[:, :0], 5))


def test_distinct_structures_are_never_overcounted():
    """distances to landmarks bound the distance between two draws from below, so the count can only be too low"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import cdist, pdist

    from eval.day_bench.recall import clusters
    rng = np.random.default_rng(1)
    x, marks = rng.random((60, 5)) * 4, rng.random((25, 5)) * 4
    D = cdist(x, marks)
    assert (pdist(D, 'chebyshev') <= pdist(x) + 1e-9).all()
    true = fcluster(linkage(pdist(x), 'complete'), 1.0, 'distance').max()
    assert 1 < len(set(clusters(D))) <= true
    assert len(set(clusters(np.repeat(D[:3], 4, 0)))) == 3 and len(clusters(D[:1])) == 1 and len(clusters(D[:0])) == 0


def test_overlap_is_100_for_draws_from_the_landscape_whatever_its_size():
    from eval.day_bench.recall import Overlap
    rng, got = np.random.default_rng(2), []
    for K in (12, 60, 300):
        x = rng.random((K, 4)) * 5
        R = np.linalg.norm(x[:, None] - x[None], axis=-1)
        o = Overlap(R)
        got.append(np.mean([o.score(o.per_mode(R[rng.integers(0, K, 500)], np.ones(500, bool), 500)) for _ in range(40)]))
        assert o.score(o.per_mode(R[:3] + 50, np.ones(3, bool), 3)) == pytest.approx(0)  # nothing nearby
        one = np.repeat(R[:1], 500, 0)  # one structure 500 times
        assert o.score(o.per_mode(one, np.ones(500, bool), 500)) < 40
        ok = np.ones(500, bool)
        assert o.score(o.per_mode(one, ok, 500, 5)) == pytest.approx(o.score(o.per_mode(one, ok, 500)))
    assert np.allclose(got, 100, atol=1.5)
