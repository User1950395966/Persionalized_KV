import unittest

from src.kv_innovation.analysis.semantic_regions import partition_raw_prompt


def regions(spans):
    return {row.region for row in spans}


class SemanticRegionTests(unittest.TestCase):
  def test_lamp1_rag_regions_are_distinct(self):
    prompt = (
        "### User History\nHistorical paper:\nTitle: A\n\n### User Instruction\n"
        "You are given an author's historical papers and a current citation-identification query.\n"
        "Select the most appropriate citation/reference for the current query from the candidate options.\n"
        "Current query:\nquery text\nCandidates:\n[1]: Paper A\n[2]: Paper B\n"
        "Answer with only the correct candidate label. Do not explain.\nAnswer:"
    )
    found = regions(partition_raw_prompt(prompt, "LaMP-1", "rag"))
    self.assertTrue({"RETRIEVED_HISTORY", "CURRENT_QUERY", "CANDIDATE_OR_LABEL_SPACE", "OUTPUT_CONSTRAINT"} <= found)


  def test_lamp2_no_profile_regions(self):
    prompt = (
        "### User Instruction\n"
        "Which category does this article relate to among the following categories? "
        "Just answer with the category name without further explanation.\n"
        "categories: [sports, politics]\narticle: current article\nCategory:"
    )
    found = regions(partition_raw_prompt(prompt, "LaMP-2", "no_profile"))
    self.assertTrue({"CURRENT_CONTENT", "CANDIDATE_OR_LABEL_SPACE", "OUTPUT_CONSTRAINT"} <= found)
    self.assertNotIn("RETRIEVED_HISTORY", found)


  def test_lamp3_pag_profile_and_history_are_separate(self):
    prompt = (
        "[User Profile]\nlikes calibrated scores\n\n[Relevant User History]\nReview: old\nUser score: 4"
        "\n\n[Current Task]\nWhat is the score of the following review on a scale of 1 to 5? "
        "Just answer with 1, 2, 3, 4, or 5 without further explanation.\nreview: new\nScore:"
        "\n\n[Instruction]\nUse the profile.\nFinal answer:"
    )
    found = regions(partition_raw_prompt(prompt, "LaMP-3", "proper_style_pag"))
    self.assertTrue({"USER_PROFILE", "RETRIEVED_HISTORY", "CURRENT_CONTENT", "CANDIDATE_OR_LABEL_SPACE"} <= found)


  def test_generation_task_content_regions(self):
    lamp5 = "### User Instruction\nGenerate a title for the following abstract of a paper.\nAbstract: text\nTitle:"
    lamp7 = (
        "### User Instruction\nRewrite the following tweet in the user's writing style while preserving its original meaning.\n"
        "Only output the rewritten tweet. Do not explain.\nOriginal tweet:\ntext\nRewritten tweet:"
    )
    self.assertIn("CURRENT_CONTENT", regions(partition_raw_prompt(lamp5, "LaMP-5", "no_profile")))
    self.assertIn("CURRENT_CONTENT", regions(partition_raw_prompt(lamp7, "LaMP-7", "no_profile")))
