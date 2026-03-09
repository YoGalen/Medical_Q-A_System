# 文件名：4_dspy_eval.py
import os
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import dspy
from dspy.teleprompt import BootstrapFewShot
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# 导入模块 2 中的检索引擎
from retriever_engine import MedicalRetriever

print("🚀 [模块 4] 启动 DSPy 优化与评测流水线...")

# 1. 初始化底座
vllm_engine = LLM(model="Qwen/Qwen2.5-3B-Instruct", enable_lora=True, max_lora_rank=16, gpu_memory_utilization=0.7)
retriever = MedicalRetriever()

class vLLMLocalQwen(dspy.LM):
    def __init__(self):
        super().__init__("vLLM-Qwen-3B")
        self.history = []
    def __call__(self, prompt=None, messages=None, **kwargs):
        fmt_prompt = prompt if prompt else "".join([f"{m['role']}:{m['content']}\n" for m in messages])
        sp = SamplingParams(temperature=0.1, max_tokens=kwargs.get("max_tokens", 256), stop=["<|im_end|>"])
        out = vllm_engine.generate([fmt_prompt], sampling_params=sp, lora_request=LoRARequest("ma", 1, "medical_qa_lora_adapter"), use_tqdm=False)
        decoded = out[0].outputs[0].text.strip()
        self.history.append({"prompt": fmt_prompt, "messages": messages or [], "outputs": [decoded], "kwargs": kwargs})
        return [decoded]

class AdvancedRM(dspy.Retrieve):
    def forward(self, queries, k=1, **kwargs):
        queries = [queries] if isinstance(queries, str) else queries
        class Pass: 
            def __init__(self, t): self.long_text = t
        return [Pass(t) for q in queries for t in retriever.search(q, top_k=k)]

dspy.settings.configure(lm=vLLMLocalQwen(), rm=AdvancedRM())

# 2. 定义 DSPy 管道
class MedicalSignature(dspy.Signature):
    context = dspy.InputField()
    question = dspy.InputField()
    answer = dspy.OutputField()

class DSPyMedicalRAG(dspy.Module):
    def __init__(self):
        super().__init__()
        self.retrieve = dspy.Retrieve(k=1)
        self.generate = dspy.ChainOfThought(MedicalSignature)
    def forward(self, question):
        ctx = self.retrieve(question).passages
        pred = self.generate(context=ctx, question=question)
        return dspy.Prediction(context=ctx, answer=getattr(pred, 'answer', str(pred)), rationale=getattr(pred, 'rationale', '无'))

# 3. 编译优化
def metric(example, pred, trace=None):
    gt_vec = retriever.embeddings.embed_query(example.answer)
    ai_vec = retriever.embeddings.embed_query(pred.answer)
    sim = cosine_similarity([gt_vec], [ai_vec])[0][0]
    return sim >= 0.85 if trace else sim

trainset = [dspy.Example(question="大夫，我今天发烧38.5度，能吃布洛芬吗？怎么吃？", answer="可以吃布洛芬。成人一次0.2-0.4g，一日1-3次，间隔大于4-6小时。").with_inputs("question")]
compiled_rag = BootstrapFewShot(metric=metric, max_bootstrapped_demos=1, max_labeled_demos=1).compile(DSPyMedicalRAG(), trainset=trainset)

# 4. 运行
print("\n结果:", compiled_rag("缺乏什么维生素会导致坏血病？").answer)