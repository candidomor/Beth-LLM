"""
Script para Contagem e Análise de Tokens de Sumários de Alta (Discharge Summaries)
MIMIC-IV-Note Explorer

Modelos avaliados:
1. Clinical-T5 (luqh/ClinicalT5-base) - Especializado no domínio clínico (SentencePiece)
2. FLAN-UL2 (google/flan-ul2) - Modelo do Google instruído (SentencePiece)
3. LLaMA-2 (NousResearch/Llama-2-7b-hf) - Modelo aberto de 7B (BPE 32k)
4. LLaMA-3 (NousResearch/Meta-Llama-3-8B-Instruct) - Modelo de última geração (BPE 128k)
5. ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT) - Clássico representacional clínico (WordPiece)
6. GPT-4 / OpenAI (cl100k_base via tiktoken) - Referência da indústria (BPE 100k)
"""

import os
import sys
import time
import json
import sqlite3
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import tiktoken

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline.academic_metrics import AcademicMetricsEvaluator
from pipeline.synthetic_fixtures import SYNTHETIC_DISCHARGE_NOTES

DB_PATH = os.path.join(BASE_DIR, 'data', 'explorer.db')
OUTPUT_CSV = os.path.join(BASE_DIR, 'data', 'discharge_token_stats.csv')
OUTPUT_JSON = os.path.join(BASE_DIR, 'data', 'discharge_token_summary.json')
ZIPF_JSON = os.path.join(BASE_DIR, 'pipeline_output', 'zipf_luhn_clinical_analysis.json')

def load_tokenizers():
    print("-> Carregando tokenizadores...")
    t0 = time.time()
    
    t5_tok = AutoTokenizer.from_pretrained('luqh/ClinicalT5-base').backend_tokenizer
    ul2_tok = AutoTokenizer.from_pretrained('google/flan-ul2').backend_tokenizer
    llama2_tok = AutoTokenizer.from_pretrained('NousResearch/Llama-2-7b-hf').backend_tokenizer
    llama3_tok = AutoTokenizer.from_pretrained('NousResearch/Meta-Llama-3-8B-Instruct').backend_tokenizer
    cbert_tok = AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT').backend_tokenizer
    gpt4_tok = tiktoken.get_encoding('cl100k_base')

    print(f"   6 tokenizadores carregados com sucesso em {time.time()-t0:.2f}s!")
    return {
        'Clinical-T5': t5_tok,
        'FLAN-UL2': ul2_tok,
        'LLaMA-2': llama2_tok,
        'LLaMA-3': llama3_tok,
        'ClinicalBERT': cbert_tok,
        'GPT-4': gpt4_tok
    }

def run_token_analysis(limit=None):
    start_total = time.time()
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Banco não encontrado em {DB_PATH}")
        
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    query = "SELECT note_id, subject_id, hadm_id, service, text FROM discharge_notes"
    if limit:
        query += f" LIMIT {limit}"
        
    print(f"-> Lendo sumários de alta do banco SQLite ({DB_PATH})...")
    cur.execute(query)
    rows = cur.fetchall()
    total_notes = len(rows)
    print(f"   Total de sumários a processar: {total_notes:,}")
    
    tokenizers = load_tokenizers()
    
    t5_be = tokenizers['Clinical-T5']
    ul2_be = tokenizers['FLAN-UL2']
    llama2_be = tokenizers['LLaMA-2']
    llama3_be = tokenizers['LLaMA-3']
    cbert_be = tokenizers['ClinicalBERT']
    gpt4_be = tokenizers['GPT-4']
    
    results = []
    
    print(f"-> Iniciando contagem de tokens nos sumários...")
    t_process_start = time.time()
    
    for idx, (note_id, subj_id, hadm_id, service, text) in enumerate(rows, 1):
        char_c = len(text)
        word_c = len(text.split())
        
        # Contagem segura e rápida
        t5_c = len(t5_be.encode(text, add_special_tokens=False).ids)
        ul2_c = len(ul2_be.encode(text, add_special_tokens=False).ids)
        llama2_c = len(llama2_be.encode(text, add_special_tokens=False).ids)
        llama3_c = len(llama3_be.encode(text, add_special_tokens=False).ids)
        cbert_c = len(cbert_be.encode(text, add_special_tokens=False).ids)
        gpt4_c = len(gpt4_be.encode(text))
        
        results.append((
            note_id,
            subj_id,
            hadm_id,
            service,
            char_c,
            word_c,
            t5_c,
            ul2_c,
            llama2_c,
            llama3_c,
            cbert_c,
            gpt4_c
        ))
        
        if idx % 500 == 0 or idx == total_notes:
            elapsed = time.time() - t_process_start
            speed = idx / elapsed if elapsed > 0 else 0
            eta = (total_notes - idx) / speed if speed > 0 else 0
            print(f"   Progresso: {idx:,}/{total_notes:,} sumários ({(idx/total_notes)*100:.1f}%) | Velocidade: {speed:.1f} sum/s | ETA: {eta:.0f}s")
            sys.stdout.flush()
            
    total_tokenization_time = time.time() - t_process_start
    print(f"-> Concluído! Tokenização finalizada em {total_tokenization_time:.2f}s ({total_notes/total_tokenization_time:.1f} sum/s)!")
    
    # Criar DataFrame
    cols = [
        'note_id', 'subject_id', 'hadm_id', 'service',
        'char_count', 'word_count',
        'tokens_clinical_t5', 'tokens_flan_ul2', 'tokens_llama2',
        'tokens_llama3', 'tokens_clinical_bert', 'tokens_gpt4'
    ]
    df = pd.DataFrame(results, columns=cols)
    
    # 1. Salvar no SQLite
    print("-> Gravando tabela `discharge_token_stats` no banco SQLite...")
    cur.execute("DROP TABLE IF EXISTS discharge_token_stats")
    df.to_sql('discharge_token_stats', conn, if_exists='replace', index=False)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_token_note_id ON discharge_token_stats (note_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_token_service ON discharge_token_stats (service)")
    conn.commit()
    conn.close()
    
    # 2. Salvar CSV
    print(f"-> Exportando dados tabulares para {OUTPUT_CSV}...")
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    
    # 3. Calcular Estatísticas Agregadas
    print("-> Calculando métricas agregadas e limites de janelas de contexto...")
    
    model_columns = {
        'Caracteres': 'char_count',
        'Palavras': 'word_count',
        'Clinical-T5': 'tokens_clinical_t5',
        'FLAN-UL2': 'tokens_flan_ul2',
        'LLaMA-2': 'tokens_llama2',
        'LLaMA-3': 'tokens_llama3',
        'ClinicalBERT': 'tokens_clinical_bert',
        'GPT-4 (cl100k)': 'tokens_gpt4'
    }
    
    stats_table = []
    thresholds = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    thresholds_data = {t: {} for t in thresholds}
    
    for label, col in model_columns.items():
        data = df[col].to_numpy()
        mean_val = float(np.mean(data))
        std_val = float(np.std(data))
        median_val = float(np.median(data))
        min_val = int(np.min(data))
        max_val = int(np.max(data))
        p25_val = float(np.percentile(data, 25))
        p75_val = float(np.percentile(data, 75))
        p90_val = float(np.percentile(data, 90))
        p95_val = float(np.percentile(data, 95))
        p99_val = float(np.percentile(data, 99))
        
        # Tokens por palavra
        tokens_per_word = float(np.mean(df[col] / df['word_count'])) if col not in ['char_count', 'word_count'] else (mean_val / float(np.mean(df['word_count'])))
        
        stats_table.append({
            'Modelo / Métrica': label,
            'Média': round(mean_val, 1),
            'Desvio Padrão': round(std_val, 1),
            'Mínimo': min_val,
            'P25 (Q1)': round(p25_val, 1),
            'Mediana': round(median_val, 1),
            'P75 (Q3)': round(p75_val, 1),
            'P90': round(p90_val, 1),
            'P95': round(p95_val, 1),
            'P99': round(p99_val, 1),
            'Máximo': max_val,
            'Tokens/Palavra': round(tokens_per_word, 2)
        })
        
        if col not in ['char_count', 'word_count']:
            for t in thresholds:
                exceed_count = int(np.sum(data > t))
                exceed_pct = round((exceed_count / total_notes) * 100, 2)
                thresholds_data[t][label] = {
                    'count': exceed_count,
                    'pct': exceed_pct
                }
                
    # 4. Análise da Lei de Zipf e Cortes de H. P. Luhn (Aula 02)
    print("-> Calculando distribuição da Lei de Zipf e zonas de corte de H. P. Luhn...")
    sample_texts_for_zipf = [r[4] for r in rows[:min(len(rows), 1000)]]
    zipf_stats = AcademicMetricsEvaluator.compute_zipf_and_luhn_analysis(sample_texts_for_zipf, top_k=25)

    summary = {
        'total_notes': total_notes,
        'calculated_at': time.strftime("%Y-%m-%d %H:%M:%S"),
        'stats_table': stats_table,
        'thresholds_exceeded': thresholds_data,
        'zipf_luhn_analysis': zipf_stats
    }
    
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    os.makedirs(os.path.dirname(ZIPF_JSON), exist_ok=True)
    with open(ZIPF_JSON, 'w', encoding='utf-8') as f:
        json.dump(zipf_stats, f, indent=2, ensure_ascii=False)
        
    print(f"-> Resumo salvo em {OUTPUT_JSON} e análise Zipf/Luhn salva em {ZIPF_JSON}!")
    print(f"===========================================================")
    print(f"   SUCESSO! Tempo total de processamento: {time.time()-start_total:.2f}s")
    print(f"===========================================================")
    
    # Exibir resumo no console
    stats_df = pd.DataFrame(stats_table)
    print("\n--- TABELA ESTATÍSTICA COMPARATIVA (SUMÁRIOS DE ALTA) ---")
    print(stats_df.to_string(index=False))
    
    print("\n--- PERCENTUAL DE DOCUMENTOS EXCEDENDO JANELAS DE CONTEXTO ---")
    thresh_df = pd.DataFrame([
        {
            'Janela (Tokens)': f"> {t:,}",
            **{model: f"{thresholds_data[t][model]['pct']}%" for model in thresholds_data[t]}
        }
        for t in thresholds
    ])
    print(thresh_df.to_string(index=False))


def run_zipf_analysis_standalone(texts=None):
    """Executa a análise da Lei de Zipf e Cortes de Luhn de forma independente (banco SQLite ou fixtures)."""
    if texts is None:
        if os.path.exists(DB_PATH):
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("SELECT text FROM discharge_notes LIMIT 500")
            texts = [r[0] for r in cur.fetchall()]
            conn.close()
        else:
            texts = [n["text"] for n in SYNTHETIC_DISCHARGE_NOTES]

    res = AcademicMetricsEvaluator.compute_zipf_and_luhn_analysis(texts, top_k=25)
    os.makedirs(os.path.dirname(ZIPF_JSON), exist_ok=True)
    with open(ZIPF_JSON, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == '__main__':
    run_token_analysis()
