"""Run frozen FastWAM with its text encoder and action model on CUDA in turns."""

from experiments.libero import gainhip_libero_policy_worker
from experiments.libero.gainhip_libero_policy import FastWAMPolicy


class StagedFastWAMPolicy(FastWAMPolicy):
    """Keep the original CUDA computation while caching one embedding per instruction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, device="cpu", **kwargs)
        self.device = "cuda"
        self.model.device = self.torch.device(self.device)
        self.action_on_cuda = False

    def move_action_model(self, device):
        text_encoder = self.model.text_encoder
        self.model.text_encoder = None
        try:
            self.model.to(device)
        finally:
            self.model.text_encoder = text_encoder

    def cache_prompt(self, instruction):
        if self.action_on_cuda:
            self.move_action_model("cpu")
            self.action_on_cuda = False
            self.torch.cuda.empty_cache()
        encoder = self.model.text_encoder
        encoder.to(self.device)
        try:
            context = self.model.encode_prompt(self.prompt_template.format(task=instruction))
        finally:
            encoder.to("cpu")
            self.torch.cuda.empty_cache()
        self.move_action_model(self.device)
        self.action_on_cuda = True
        self.prompt_cache[instruction] = context

    def predict(self, obs, instruction, *, seed):
        if instruction not in self.prompt_cache:
            self.cache_prompt(instruction)
        return super().predict(obs, instruction, seed=seed)


if __name__ == "__main__":
    gainhip_libero_policy_worker.main(fastwam_policy=StagedFastWAMPolicy)
