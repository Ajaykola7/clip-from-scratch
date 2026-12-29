import pathlib
import tempfile
import unittest

import numpy as np
import torch

import evaluate
from clip import data
from clip.model import Clip, Pictures, Sentences, load, save
from train import RUNS, batch, fit


class Scenes(unittest.TestCase):
    def test_shapes_cover_what_they_should(self):
        for shape in data.SHAPES:
            covered = data.mask(shape, 16, 16, 8)
            self.assertTrue(covered.any() and not covered.all(), shape)
            self.assertEqual(covered.sum(), covered[:, ::-1].sum())                         # each is symmetric left to right
        self.assertTrue(data.mask("circle", 16, 16, 8)[16, 16] and not data.mask("ring", 16, 16, 8)[16, 16])
        self.assertGreater(data.mask("square", 16, 16, 8).sum(), data.mask("cross", 16, 16, 8).sum())
        triangle = data.mask("triangle", 16, 16, 8)
        self.assertGreater(triangle[20].sum(), triangle[10].sum())                          # wider at the bottom
        self.assertRaises(ValueError, data.mask, "star", 16, 16, 8)

    def test_a_picture_shows_its_colour_where_its_shape_is(self):
        rng = np.random.default_rng(0)
        for colour, shape in data.PAIRS:
            things = [(colour, shape, 16.0, 16.0, 8.0)]
            picture = data.draw(things, rng)
            inside = data.mask(shape, 16, 16, 8)
            self.assertEqual((picture.shape, picture.dtype), ((32, 32, 3), np.float32))
            np.testing.assert_allclose(picture[inside].mean(0) / picture[inside].mean(0).max(), np.array(data.COLOURS[colour]) / max(data.COLOURS[colour]), atol=0.01)
            self.assertLess(picture[~inside].mean(), 0.2)                                   # the rest is dark

    def test_held_out_combinations_are_never_drawn_in_training(self):
        self.assertEqual((len(data.PAIRS), len(data.SEEN), len(data.HELD_OUT)), (30, 24, 6))
        rng = np.random.default_rng(1)
        drawn = {(thing[0], thing[1]) for things in data.scenes(3000, rng) for thing in things}
        self.assertEqual(drawn, set(data.SEEN))
        for colour in data.COLOURS:                                                         # yet every colour and every shape is seen in some other combination
            self.assertGreaterEqual(sum(pair[0] == colour for pair in data.SEEN), 3)
        for shape in data.SHAPES:
            self.assertGreaterEqual(sum(pair[1] == shape for pair in data.SEEN), 3)

    def test_two_things_differ_and_do_not_touch(self):
        rng = np.random.default_rng(2)
        for _ in range(300):
            first, second = data.two(rng, data.SEEN)
            self.assertTrue(first[0] != second[0] and first[1] != second[1])
            self.assertGreater(np.hypot(first[2] - second[2], first[3] - second[3]), first[4] + second[4] + 2)
            for thing in (first, second):
                self.assertTrue(thing[4] <= thing[2] <= 32 - thing[4] and thing[4] <= thing[3] <= 32 - thing[4])

    def test_sentences_say_where_things_are(self):
        left, right = ("red", "circle", 8.0, 16.0, 4.0), ("blue", "square", 24.0, 17.0, 4.0)
        self.assertEqual(data.caption([left, right]), "a red circle left of a blue square")
        self.assertEqual(data.caption([right, left]), "a blue square right of a red circle")
        top, bottom = ("green", "ring", 15.0, 6.0, 4.0), ("white", "cross", 16.0, 25.0, 4.0)
        self.assertEqual(data.caption([top, bottom]), "a green ring above a white cross")
        self.assertEqual(data.caption([bottom, top]), "a white cross below a green ring")
        self.assertEqual(data.caption([left]), "a red circle")

    def test_swapped_sentences_use_the_same_words(self):
        things = [("red", "circle", 8.0, 16.0, 4.0), ("blue", "square", 24.0, 17.0, 4.0)]
        self.assertEqual(data.swapped_colours(things), "a blue circle left of a red square")
        self.assertEqual(sorted(data.swapped_colours(things).split()), sorted(data.caption(things).split()))
        self.assertEqual(data.swapped_relation(things), "a red circle right of a blue square")
        rng = np.random.default_rng(3)
        for _ in range(100):
            things = data.two(rng, data.SEEN)
            self.assertEqual(len({data.caption(things), data.swapped_colours(things), data.swapped_relation(things)}), 3)
            self.assertEqual(data.swapped_relation(things[::-1]).replace(data.OPPOSITE[data.relation(*things[::-1])], "X"),
                             data.caption(things[::-1]).replace(data.relation(*things[::-1]), "X"))

    def test_tokens(self):
        rows = data.tokens(["a red circle", "a red circle left of a blue square"])
        self.assertEqual(rows.shape, (2, data.LENGTH))
        self.assertEqual([data.WORDS[i] for i in rows[0][:5]], ["<start>", "a", "red", "circle", "<pad>"])
        self.assertEqual((rows[1] != 0).sum(), 9)
        self.assertTrue(all(word in data.WORDS for sentence in (data.caption(t) for t in data.scenes(200, np.random.default_rng(4))) for word in sentence.split()))


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Clip()
        self.rng = np.random.default_rng(0)

    def test_embeddings_have_length_one(self):
        pictures, tokens, _ = batch(8, self.rng)
        seen, said = self.model.embed_pictures(torch.from_numpy(pictures)), self.model.embed_sentences(torch.from_numpy(tokens))
        self.assertEqual((seen.shape, said.shape), ((8, 64), (8, 64)))
        torch.testing.assert_close(seen.norm(dim=1), torch.ones(8))
        torch.testing.assert_close(said.norm(dim=1), torch.ones(8))

    def test_padding_does_not_change_a_sentence(self):
        short = data.tokens(["a red circle"])
        model = Sentences().eval()
        longer = np.zeros((1, data.LENGTH), np.int64)
        longer[0, :4] = short[0, :4]
        torch.testing.assert_close(model(torch.from_numpy(short)), model(torch.from_numpy(longer)))
        other = short.copy()
        other[0, 2] = data.WORDS.index("blue")
        self.assertGreater((model(torch.from_numpy(short)) - model(torch.from_numpy(other))).abs().max().item(), 1e-3)

    def test_word_order_reaches_the_sentence_encoder(self):
        model = Sentences().eval()
        a, b = data.tokens(["a red circle left of a blue square", "a blue circle left of a red square"])
        self.assertGreater((model(torch.from_numpy(a[None])) - model(torch.from_numpy(b[None]))).abs().max().item(), 1e-3)

    def test_position_reaches_the_picture_encoder(self):
        model = Pictures().eval()
        rng = np.random.default_rng(1)
        picture = torch.from_numpy(data.draw([("red", "circle", 8.0, 16.0, 5.0)], rng)).permute(2, 0, 1)[None]
        self.assertGreater((model(picture) - model(picture.flip(3))).abs().max().item(), 1e-3)

    def test_loss_at_the_start_and_for_a_perfect_match(self):
        pictures, tokens, _ = batch(16, self.rng, share_of_two=1.0)
        loss = self.model.loss(torch.from_numpy(pictures), torch.from_numpy(tokens)).item()
        self.assertTrue(1.5 < loss < 5.0)                                                   # near log(16) = 2.77 before any training

        class Perfect(Clip):                                                                # both encoders give row k the k-th unit vector
            def embed_pictures(self, pictures):
                return torch.eye(64)[:len(pictures)]

            def embed_sentences(self, tokens):
                return torch.eye(64)[:len(tokens)]

        self.assertLess(Perfect().loss(torch.from_numpy(pictures), torch.from_numpy(tokens)).item(), 1e-4)

    def test_extra_wrong_sentences_only_add_to_the_loss(self):
        pictures, tokens, extra = batch(16, self.rng, hard=True, share_of_two=1.0)
        self.assertEqual(extra.shape, (32, data.LENGTH))
        plain = self.model.loss(torch.from_numpy(pictures), torch.from_numpy(tokens))
        harder = self.model.loss(torch.from_numpy(pictures), torch.from_numpy(tokens), torch.from_numpy(extra))
        self.assertGreater(harder.item(), plain.item())
        self.assertIsNone(batch(16, self.rng, hard=True, share_of_two=0.0)[2])

    def test_temperature_is_learned_or_held(self):
        self.assertAlmostEqual(1 / self.model.scale().item(), 0.07, places=5)
        self.assertTrue(self.model.sharpness.requires_grad)
        held = Clip(1.0, learn_temperature=False)
        self.assertFalse(held.sharpness.requires_grad)
        self.assertAlmostEqual(held.scale().item(), 1.0, places=6)
        with torch.no_grad():
            self.model.sharpness.fill_(10.0)
        self.assertEqual(self.model.scale().item(), 100.0)                                  # capped

    def test_learns_to_name_single_shapes(self):
        """After 150 steps the model picks the right sentence for a one-shape picture out of 24 far more often
        than chance. (About 0.5 where the limit is 0.25 and chance is 0.04, on each of three seeds tried.)"""
        fit(self.model, 150, 64, "cpu", np.random.default_rng(0), every=1000)
        rng = np.random.default_rng(5)
        listed = [data.one(rng, [pair]) for pair in data.SEEN for _ in range(5)]
        self.model.eval()
        with torch.no_grad():
            seen = self.model.embed_pictures(torch.from_numpy(data.pictures(listed, rng)))
            said = self.model.embed_sentences(torch.from_numpy(data.tokens([f"a {c} {s}" for c, s in data.SEEN])))
        right = ((seen @ said.T).argmax(1) == torch.arange(24).repeat_interleave(5)).float().mean().item()
        self.assertGreater(right, 0.25)

    def test_saving(self):
        pictures, tokens, _ = batch(4, self.rng)
        with tempfile.TemporaryDirectory() as folder:
            save(self.model, pathlib.Path(folder) / "m.pt", run="x")
            again, stored = load(pathlib.Path(folder) / "m.pt")
        self.assertEqual(stored["run"], "x")
        self.model.eval()
        torch.testing.assert_close(self.model.embed_pictures(torch.from_numpy(pictures)), again.embed_pictures(torch.from_numpy(pictures)))


class Scoring(unittest.TestCase):
    def test_test_sets(self):
        sets = evaluate.test_sets()
        self.assertEqual({name: len(listed) for name, (listed, _) in sets.items()}, {"seen": 1200, "held": 600, "pairs": 2000, "mixed": 1000})
        self.assertTrue(all((things[0][0], things[0][1]) in data.HELD_OUT for things in sets["held"][0]))
        self.assertTrue(all(any((t[0], t[1]) in data.HELD_OUT for t in things) for things in sets["mixed"][0]))
        self.assertTrue(all((t[0], t[1]) in data.SEEN for things in sets["pairs"][0] for t in things))
        np.testing.assert_array_equal(sets["held"][1], evaluate.test_sets()["held"][1])     # the same every time

    def test_an_untrained_model_is_at_chance(self):
        torch.manual_seed(0)
        model = Clip().eval()
        rng = np.random.default_rng(0)
        listed = [data.two(rng, data.SEEN) for _ in range(400)]
        row = evaluate.telling_apart(model, listed, data.pictures(listed, rng))
        self.assertTrue(0.3 < row["colours_swapped"] < 0.7 and 0.3 < row["relation_reversed"] < 0.7)
        singles = [data.one(rng, [pair]) for pair in data.PAIRS for _ in range(10)]
        self.assertLess(evaluate.naming(model, singles, data.pictures(singles, rng))["right"], 0.2)

    def test_finding_counts_identical_sentences_once(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        listed = [data.one(rng, [("red", "circle")]) for _ in range(6)] + [data.one(rng, [("blue", "cross")]) for _ in range(6)]
        row = evaluate.finding(Clip().eval(), listed, data.pictures(listed, rng))
        self.assertEqual(row["sentences"], 2)
        self.assertEqual(row["in_first_five"], 1.0)

    def test_runs(self):
        self.assertEqual(set(RUNS), {"main", "hard-negatives", "small-batch", "temperature-1"})


if __name__ == "__main__":
    unittest.main()
