FROM huggingface/transformers-pytorch-amd-gpu
WORKDIR /usr/local/empathy_finetune

COPY requirements.txt ./
COPY torch_test.py ./

COPY dataset ./dataset/
COPY bert_classifier.py ./

RUN pip install -r requirements.txt
RUN python3 torch_test.py
