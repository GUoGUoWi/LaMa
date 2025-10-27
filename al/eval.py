import json
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
import re
import parameter as para
import utils

def eval_model(model_name,llm,data_path,lora_file_path=None):
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=512, stop=para.stop_tokens)
    
    questions, groundtruths = utils.BatchDatasetLoader(data_path, -1)[0]
    
    if para.is_zero_shot:
        tmp = "You are supposed to give an answer to a given problem."
    else:
        tmp ="You are supposed to give an answer to a given problem.\n\n\nProblem:\n{qestion}\nSolution:\n{answer}\n"
        tmp=tmp.format_map(para.few_shot)
    prefix = "\nProblem:\n{qestion}\nSolution:\n"
    input_strs=[tmp+prefix.format(qestion=q) for q in questions]
    if lora_file_path is not None:
        outputs = llm.generate(input_strs, sampling_params, lora_request=LoRARequest("29500",1,lora_file_path))
    else:
        outputs = llm.generate(input_strs, sampling_params)
    
    outputs = [output.outputs[0].text for output in outputs]
    correct, wrong = 0, 0
    for output, groundtruth in zip(outputs, groundtruths):
        pred = re.split('|'.join(para.triggers), output)[-1]
        pred = pred.strip('\n').rstrip('.').rstrip('/').strip(' ')
        pred=re.findall(r'\b(A|B|C|D|E)\b', pred.upper())
        if len(pred)>0:
            pred = pred[0]
            label = re.split('|'.join(para.triggers), groundtruth)[-1]
            label = label.strip('\n').rstrip('.').rstrip('/').strip(' ')
            _label= re.findall(r'\b(A|B|C|D|E)\b', label.upper())
            if len(_label)==1 :
                label = _label[0]
                if label==pred:
                    correct+=1
                else:
                    wrong+=1
            else:
                wrong+=1
        else:
            wrong+=1
    return model_name,correct/(correct+wrong)

if __name__ == "__main__":
    data_path = "./data/choice_test_data_500_1.json"
    base_model_path =  "./model/qwen0.6b1"
    device_idx = "0,1"
    lora_file_path = f"{para.temp_dir}qwen0.6b1_sft"
    eval_model(base_model_path=base_model_path,
               data_path=data_path,
               device_idx=device_idx,
               lora_file_path=lora_file_path)