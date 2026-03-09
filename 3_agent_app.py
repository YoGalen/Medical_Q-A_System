# 文件名：3_agent_app.py
import os
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import gradio as gr
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_community.tools import DuckDuckGoSearchRun
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# 导入模块 2 中的检索引擎
from retriever_engine import MedicalRetriever

print("🚀 [模块 3] 启动 LangGraph Agent 业务集群...")

# 1. 启动 vLLM 底座
vllm_engine = LLM(
    model="Qwen/Qwen2.5-3B-Instruct", enable_lora=True, max_lora_rank=16,
    gpu_memory_utilization=0.8, max_model_len=4096, dtype="auto"
)
lora_path = "medical_qa_lora_adapter"

def local_llm_generate(prompt: str, max_tokens=256) -> str:
    sampling_params = SamplingParams(temperature=0.1, max_tokens=max_tokens, stop=["<|im_end|>"])
    outputs = vllm_engine.generate(
        prompts=[prompt], sampling_params=sampling_params,
        lora_request=LoRARequest("med_adapter", 1, lora_path), use_tqdm=False
    )
    return outputs[0].outputs[0].text.strip()

# 2. 初始化组件
retriever = MedicalRetriever()
web_search_tool = DuckDuckGoSearchRun()

# 3. 定义 LangGraph 状态机
class AgentState(TypedDict):
    question: str; intent: str; context: str; relevance: str; final_answer: str

def node_intent(state: AgentState):
    intent = local_llm_generate(f"将问题分类为：【日常闲聊】、【看病求药】、【超纲问题】。问题：{state['question']}\n分类：", 10)
    intent = "日常闲聊" if "闲聊" in intent else "看病求药" if any(x in intent for x in ["看病","药","医"]) else "超纲问题"
    return {"intent": intent}

def node_local_retrieval(state: AgentState):
    res = retriever.search(state["question"], top_k=1)
    return {"context": res[0] if res else "无相关资料"}

def node_eval(state: AgentState):
    ans = local_llm_generate(f"判断资料是否能回答问题。资料：{state['context']} 问题：{state['question']}。只输出 YES 或 NO：", 5).upper()
    return {"relevance": "YES" if "YES" in ans else "NO"}

def node_web_search(state: AgentState):
    return {"context": web_search_tool.run(f"医学 {state['question']}")}

def node_generate(state: AgentState):
    if state.get("intent") == "日常闲聊": ans = "您好！我是专业医疗助手，我们聊点健康话题吧！"
    elif state.get("intent") == "超纲问题": ans = "抱歉，这超出了我的医疗解答范围。"
    else:
        prompt = f"你是一个专业的医疗AI助手。请严格根据提供的【参考资料】回答【患者问题】。如果不足以回答请致歉。\n\n【参考资料】：{state.get('context')}\n【患者问题】：{state['question']}\n\n回答：\n"
        ans = local_llm_generate(prompt, 256)
    return {"final_answer": ans}

# 编排图
workflow = StateGraph(AgentState)
for n, f in zip(["intent","local_retrieval","eval","web","generate"], 
                [node_intent, node_local_retrieval, node_eval, node_web_search, node_generate]):
    workflow.add_node(n, f)

workflow.set_entry_point("intent")
workflow.add_conditional_edges("intent", lambda s: "local_retrieval" if s["intent"]=="看病求药" else "generate")
workflow.add_edge("local_retrieval", "eval")
workflow.add_conditional_edges("eval", lambda s: "generate" if s["relevance"]=="YES" else "web")
workflow.add_edge("web", "generate")
workflow.add_edge("generate", END)
agent_app = workflow.compile()

# 4. Gradio 界面
def chat_with_agent(user_query):
    final_ans = ""
    for output in agent_app.stream({"question": user_query}):
        for node_name, node_state in output.items():
            if "final_answer" in node_state: final_ans = node_state["final_answer"]
    return final_ans

if __name__ == "__main__":
    demo = gr.Interface(fn=chat_with_agent, inputs="text", outputs="text", title="🩺 LangGraph 医疗 Agent")
    demo.launch(server_name="0.0.0.0", share=True)