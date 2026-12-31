# Chatty-KG: Conversational Question Answering over Knowledge Graphs

Chatty-KG is a multi-agent system that answers questions over a knowledge graph in a conversation. Its LLM agents track the dialogue, link entities and relations, and generate SPARQL queries. It needs no fine-tuning and no pre-processing of the graph.

**Paper:** [Chatty-KG: A Multi-Agent AI System for On-Demand Conversational Question Answering over Knowledge Graphs](https://doi.org/10.1145/3786632), SIGMOD 2026. [arXiv](https://arxiv.org/abs/2511.20940)

**Main result:** With GPT-4o, Chatty-KG reaches an F1 score of 80.39 on DBLP single-turn questions. KGQAn reaches 54.79, ColBERT 55.29 and GraphRAG 38.99. On the MAG graph, it answers a question in 3.1 seconds on average, compared with 19.4 seconds for KGQAn.

[Installation](#installation) | [Run Chatty-KG](#running-chattykg) | [Citation](#citation)

![Chatty-KG architecture](chatty_kg.png)

Running ChattyKG
-------------
- - - - 

### Installation
 
* Clone the repo
* Create `venv` Conda environment (Python >= 3.10) and install pip requirements.
```
conda create --name venv
conda activate venv
pip install -r requirements.txt
```

### Download the required Embedding:
- Download wiki-news-300d-1M.zip from this [link](https://fasttext.cc/docs/en/english-vectors.html)
- Extract the downloaded script
- Create Data directory
- Move the extracted file to the data directory

### Running ChattyKG

ChattyKG uses a similarity module for relation linking, a pre-requisite step is to run the module server using the following command
 ```
 conda activate venv
 python word_embedding/server.py 127.0.0.1 9600
 ```

ChattyKG takes as an input a JSON file containing all questions in the following format:
```
{
    "question": 
    [
        {
            "string": question text
            "language": "en"
        }
   ],
   "id": question id,
   "answers": []
}
```
* To run ChattyKG in this mode, you need a script that opens the questions' file then calls ChattyKG module to answer the questions.
* To call the ChattyKG module you should use the following code:

```python
from chattykg import ChattyKG

my_chattykg = ChattyKG()
answers = my_chattykg.ask(question_text=question_text, question_id=question['id'], knowledge_graph=knowledge_graph)
```

## Citation

If you use this work, please cite:

```bibtex
@article{chattykg,
  author  = {Reham Omar and Abdelghny Orogat and Ibrahim Abdelaziz and Omij Mangukiya and Panos Kalnis and Essam Mansour},
  title   = {Chatty-KG: A Multi-Agent AI System for On-Demand Conversational Question Answering over Knowledge Graphs},
  journal = {Proc. ACM Manag. Data},
  volume  = {4},
  number  = {1},
  pages   = {18:1--18:26},
  year    = {2026},
  doi     = {10.1145/3786632}
}
```

## License

Copyright 2026 Concordia Data Systems (CoDS) Lab, Concordia University, and the authors. Licensed under the [Apache License 2.0](LICENSE).
