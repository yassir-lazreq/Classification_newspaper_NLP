import re

def clean_text(text: str) -> str:
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove news agency tags
    text = re.sub(r'\(reuters\)|reuters -|\(ap\)|ap -', ' ', text)
    
    # 3. Replace backslash artifacts with a SPACE
    text = re.sub(r'\\[a-z]', ' ', text)
    
    # 4. Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)
    
    # 5. Replace punctuation with a SPACE
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # 6. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text