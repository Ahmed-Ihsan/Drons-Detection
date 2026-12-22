import unittest

from noor_tasks.update_docs import HERE, TRACKERS, remove_todo, tracking_docs

NOTES = "intro\n## المتبقي\n\n1. first\n   more\n2. second _hud.mp4\n3. third\n"


def rows():
    out = []
    for i, t in enumerate(TRACKERS):
        out += [{"tracker": t, "video": "all", "on_target_pct": f"5{i}.5", "id_changes": f"{i}", "labelled_visible": "600"},
                {"tracker": t, "video": "drone_short_3", "on_target_pct": f"4{i}.5"},
                {"tracker": t, "video": "street-traffic", "false_alarm_pct": "11.1"},
                {"tracker": t, "video": "person-bicycle-car", "false_alarm_pct": "22.2"}]
    return out


class UpdateDocsTest(unittest.TestCase):
    def test_removes_a_finished_item_and_renumbers(self):
        self.assertEqual(remove_todo(NOTES, "_hud.mp4"), "intro\n## المتبقي\n\n1. first\n   more\n2. third\n")
        self.assertEqual(remove_todo(NOTES, "not there"), NOTES)

    def test_fills_the_real_files_from_the_csv(self):
        readme, notes = ((HERE / n).read_text(encoding="utf-8") for n in ("README.md", "nots.md"))
        for _ in range(2):  # running it again must work too
            readme, notes = tracking_docs(readme, notes, rows(), 668)
        for text in (readme, notes):
            self.assertIn("| Distance tracker | 50.5% | 40.5% | 0 |", text)
            self.assertIn("11.1%", text)
        self.assertIn("**50.5%** of the 600 labelled frames", readme)
        self.assertNotIn("draft labels", readme)
        self.assertNotIn("labels are drafts", readme)
        self.assertNotIn("مؤقتة", notes)


if __name__ == "__main__":
    unittest.main()
