# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from ..pet.prompt import Prompt


class PromptMixin:
    prompt: Prompt

    def attach_prompt(self, prompt: Prompt):
        self.prompt = prompt

    def detach_prompt(self):
        prompt, self.prompt = getattr(self, "prompt", None), None
        return prompt

    def add_prompt(self, x):
        if isinstance(getattr(self, "prompt", None), Prompt):
            x = self.prompt(x)
        return x

    def reduce_prompt(self, x):
        if isinstance(getattr(self, "prompt", None), Prompt):
            x = self.prompt.reduce(x)
        return x
