"""Four S1 tasks, each trained independently with the proven basketball codec."""
from gae_wam.datasets.astribot_basketball import AstribotBasketballDataset, TASK


class AstribotSingleTaskDataset(AstribotBasketballDataset):
    def __init__(self, *args, override_instruction=None, **kwargs):
        if override_instruction is not None:
            raise ValueError("Keep each source episode's instruction; do not override it")
        super().__init__(*args, override_instruction=TASK, **kwargs)
        profiles = {r["profile"] for r in self.records}
        if len(profiles) != 1 or not all(r["task"].strip() for r in self.records):
            raise ValueError("Expected one task family with nonempty episode instructions")
        self.profile = next(iter(profiles))
        self._texts = {}

    def _prompt_and_text(self, record):
        from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset, DEFAULT_PROMPT
        prompt = DEFAULT_PROMPT.format(task=record["task"])
        if prompt not in self._texts:
            self._texts[prompt] = RobotVideoDataset._get_cached_qwen_context(self, prompt)
        return prompt, self._texts[prompt]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["dataset_name"] = "astribot_" + self.profile
        return sample
