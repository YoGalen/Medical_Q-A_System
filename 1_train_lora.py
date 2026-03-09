# 文件名：1_train_lora.py
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import gc

def main():
    print("🚀 [模块 1] 开始执行医疗大模型 LoRA 微调...")
    gc.collect()
    torch.cuda.empty_cache()

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    
    # 1. 加载量化模型
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map={"": 0})

    # 2. 注入 LoRA
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=16, lora_alpha=16, 
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

    # 3. 处理数据
    prompt_template = "{instruction}\n\n{input}\n\n回答：\n{output}"
    def formatting_prompts_func(examples):
        texts = [prompt_template.format(instruction=i, input=inp, output=o) + tokenizer.eos_token 
                 for i, inp, o in zip(examples["instruction"], examples["input"], examples["output"])]
        return {"text": texts}
    
    dataset = load_dataset("json", data_files="medical_data.json", split="train")
    dataset = dataset.map(formatting_prompts_func, batched=True)

    # 4. 开始训练
    sft_config = SFTConfig(
        dataset_text_field="text", max_length=512, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, warmup_steps=5, max_steps=30, learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5, optim="paged_adamw_8bit", output_dir="outputs", save_strategy="no"
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=sft_config)
    trainer.train()

    # 5. 保存产物
    save_path = "medical_qa_lora_adapter"
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"✅ 微调完成！权重已保存至: {save_path}")

if __name__ == "__main__":
    main()