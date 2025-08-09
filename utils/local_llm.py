from langchain_community.llms import LlamaCpp

def load_llm(llm_model_path):
    print(f"Loading local Llama model from {llm_model_path}...")
    try:
        llm = LlamaCpp(
            model_path=llm_model_path,
            temperature=0.1,
            max_tokens=2000,
            n_gpu_layers=-1,
            n_batch=512,
            n_ctx=4096,
            verbose=False,
        )
        return llm
    except FileNotFoundError:
        print(f"Error: The model file '{llm_model_path}' was not found.")
        return None
    except Exception as e:
        print(f"An error occurred loading the LLM: {e}")
        return None
