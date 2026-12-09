"""
pipeline/synthetic_fixtures.py
Fixtures e Sumários de Alta 100% Sintéticos para Testes de Integração e Modo Mock.
Conformidade rigorosa com PhysioNet DUA: NÃO contém nenhum texto de pacientes reais do MIMIC-IV.
Inclui trava de segurança para impedir a poluição de tabelas do artigo com dados mock.
"""

from typing import Dict, Any, List

# Trava de Segurança de Governança
def assert_safety_flag_for_sbc_tables(is_mock: bool, allow_mock: bool = False):
    """
    Trava de governança que impede que resultados simulados/mock sejam
    acidentalmente exportados para as tabelas finais do artigo da SBC.
    """
    if is_mock and not allow_mock:
        raise PermissionError(
            "[VIOLAÇÃO DE GOVERNANÇA CIENTÍFICA] Tentativa de exportar dados sintéticos/mock "
            "para as tabelas finais do artigo SBC com a flag allow_mock_in_final_sbc_tables=False. "
            "Apenas avaliações empíricas com o modelo real em dados autorizados são permitidas no artigo final."
        )

# ==============================================================================
# SUMÁRIOS DE ALTA FICTÍCIOS E SINTÉTICOS (SEM DADOS REAIS DO PHYSIONET)
# ==============================================================================

SYNTHETIC_DISCHARGE_NOTES: List[Dict[str, Any]] = [
    {
        "synthetic_id": "SYNTH-DS-001-EXCELLENT",
        "description": "Sumário sintético de alta qualidade (Nível I): completo, nexo causal explícito, posologia íntegra e restrições funcionais claras.",
        "service": "MEDICINE",
        "is_synthetic": True,
        "text": """Service: MEDICINE
Allergies: Penicillin (Rash)
Chief Complaint: Acute shortness of breath, bilateral lower extremity edema, and orthopnea.
Major Surgical or Invasive Procedure: Bedside thoracentesis (right hemithorax, 800 mL removed).
History of Present Illness: 67yo male with documented history of ischemic cardiomyopathy (ejection fraction 30%) who presented with progressive dyspnea and 4 kg weight gain over 5 days following dietary non-adherence.
Past Medical History: Ischemic heart failure, Type 2 Diabetes Mellitus, Stage 3 Chronic Kidney Disease.
Brief Hospital Course: Patient was admitted for acute decompensated heart failure with volume overload. Intravenous furosemide 40 mg twice daily was initiated with brisk diuresis (net negative 4.5 L over 72 hours). Dyspnea, orthopnea, and lower extremity edema resolved completely. Renal panel stabilized (creatinine 1.3 mg/dL). Transitioned to oral diuretic regimen prior to discharge.
Discharge Diagnosis: Acute decompensated heart failure secondary to dietary excess of sodium.
Discharge Medications:
1. Furosemide 40 mg PO DAILY
2. Carvedilol 12.5 mg PO BID
3. Lisinopril 5 mg PO DAILY
4. Empagliflozin 10 mg PO DAILY
Discharge Condition: Mental Status: Alert, oriented x 3. Ambulatory without assistance.
Discharge Instructions:
You were hospitalized for heart failure exacerbation caused by excess fluid in your lungs.
1. Limit daily fluid intake to no more than 1.5 liters per day.
2. Maintain a strict low-sodium diet (less than 2 grams of salt per day).
3. Do not engage in heavy lifting (> 10 lbs) or strenuous aerobic exertion for the next 2 weeks.
4. Weigh yourself daily every morning.
Sinais de Alarme (When to seek immediate emergency care):
Call your physician immediately or go to the nearest emergency room if you experience: sudden shortness of breath, chest pressure or pain, swelling in legs worsening rapidly, or weight gain greater than 3 pounds in 24 hours.
Followup Instructions: Follow up with Dr. Smith in Heart Failure Clinic in 7 days."""
    },
    {
        "synthetic_id": "SYNTH-DS-002-DEFICIENT-POSOLOGY",
        "description": "Sumário sintético com falhas posológicas e siglas proibidas (Nível III): uso de 'QD', ausência de via e omissão de sinais de alarme.",
        "service": "SURGERY",
        "is_synthetic": True,
        "text": """Service: SURGERY
Allergies: No Known Allergies
Chief Complaint: Right lower quadrant abdominal pain.
Major Surgical or Invasive Procedure: Laparoscopic appendectomy.
History of Present Illness: 28yo female presented with 24 hours of periumbilical pain migrating to right iliac fossa.
Brief Hospital Course: Underwent uncomplicated appendectomy. Tolerated oral diet on postoperative day 1. Pain well controlled.
Discharge Diagnosis: Acute gangrenous appendicitis.
Discharge Medications:
1. Acetaminophen 500 mg QD
2. Ibuprofen 400 mg
3. Cephalexin
Discharge Condition: Stable, ambulatory.
Discharge Instructions: Resume normal activities as tolerated. Return if problems arise."""
    },
    {
        "synthetic_id": "SYNTH-DS-003-CONTRADICTION",
        "description": "Sumário sintético com inconsistência clínica frontal (Nível IV): admissão por dor torácica coronariana, mas alta documentada como colecistite sem justificativa.",
        "service": "CARDIOLOGY",
        "is_synthetic": True,
        "text": """Service: CARDIOLOGY
Allergies: Aspirin (Anaphylaxis)
Chief Complaint: Crushing retrosternal chest pain radiating to left arm with diaphoresis.
Major Surgical or Invasive Procedure: None.
History of Present Illness: 55yo male with hypertension and tobacco use presented with 2 hours of acute chest pain concerning for acute coronary syndrome. Patient strictly denies any abdominal pain, nausea or vomiting.
Brief Hospital Course: Troponin levels were negative x 3. EKG showed no acute ST-T changes. Patient remained asymptomatic throughout stay.
Discharge Diagnosis: Acute calculous cholecystitis with biliary pancreatitis.
Discharge Medications:
1. Aspirin 81 mg PO DAILY
2. Metoprolol Tartrate 25 mg PO BID
Discharge Condition: Stable.
Discharge Instructions: Take your medications. Follow up in clinic."""
    }
]

# ==============================================================================
# SUMÁRIOS DE ALTA 100% PSIQUIÁTRICOS SINTÉTICOS (ESPELHO FIEL DO CORPUS)
# ==============================================================================

SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES: List[Dict[str, Any]] = [
    {
        "synthetic_id": "SYNTH-PSYCH-001-EXCELLENT",
        "description": "Sumário psiquiátrico sintético de alta qualidade (Nível I): subtítulos no BHC, MSE completo, reconciliação íntegra e plano de segurança 988.",
        "service": "PSYCHIATRY",
        "is_synthetic": True,
        "text": """Service: PSYCHIATRY
Allergies: No Known Allergies / Adverse Drug Reactions
Chief Complaint: Worsening depressive mood and active suicidal ideation with plan.
Major Surgical or Invasive Procedure: None.
History of Present Illness: 34yo female with Bipolar I Disorder who presented on Section 12 after reporting worsening depressive symptoms, insomnia for 5 days, and active suicidal ideation after discontinuing mood stabilizer 3 weeks ago.
Past Medical History: Hypothyroidism (well controlled).
Past Psychiatric History: Bipolar I Disorder, two prior inpatient admissions, no prior suicide attempts.
Medications on Admission:
1. Levothyroxine 50 mcg PO DAILY
2. Quetiapine 50 mg PO QHS (non-adherent)
Brief Hospital Course:
# Legal Status: Admitted under Section 12, transitioned to Conditional Voluntary status on hospital day 2.
# Psychiatric Course: Patient engaged actively in group therapy and individual CBT. Lamotrigine was initiated at 25 mg PO DAILY for bipolar depression with careful skin monitoring and tolerated without rash. Quetiapine was titrated to 150 mg PO QHS for sleep and mood stabilization. Suicidal ideation completely resolved by hospital day 4; patient contracted for safety.
# Medical: TSH normal; routine labs unremarkable.
Discharge Diagnosis: Bipolar I Disorder, current episode depressed, severe without psychotic features.
Discharge Medications:
1. Lamotrigine 25 mg Tablet
Sig: One (1) Tablet PO DAILY (Every Day).
Disp:*30 Tablet(s)* Refills:*0*
2. Quetiapine 150 mg Tablet
Sig: One (1) Tablet PO QHS (at bedtime).
3. Levothyroxine 50 mcg PO DAILY
Discharge Condition:
Mental Status: Alert, cooperative, linear thought process, mood 'much better', affect congruent, denies suicidal or homicidal ideation, fair insight and judgment.
Activity Status: Ambulatory without assistance.
Discharge Disposition: Home
Discharge Instructions:
1. Take your psychiatric medications every day as prescribed; do not stop taking your medications abruptly without consulting your psychiatrist.
2. Avoid driving or operating heavy machinery if experiencing sedation from quetiapine.
3. Abstain from alcohol and illicit substances, as they destabilize mood and interact with medications.
4. Safety Plan and Emergency Red Flags: Call 988 (Suicide & Crisis Lifeline) or go to the nearest Emergency Department (or call 911) immediately if suicidal thoughts return, if you feel unable to stay safe, or if you develop any skin rash (risk of Stevens-Johnson Syndrome) while taking lamotrigine.
Followup Instructions: Follow up with Dr. Patel at Outpatient Psychiatry Clinic in 5 days (appointment confirmed)."""
    },
    {
        "synthetic_id": "SYNTH-PSYCH-002-DEFICIENT",
        "description": "Sumário psiquiátrico sintético marginal (Nível III): uso de sigla proibida 'QD', omissão de via/frequência e instruções sem plano de segurança.",
        "service": "PSYCHIATRY",
        "is_synthetic": True,
        "text": """Service: PSYCHIATRY
Allergies: Lithium (Tremor / Toxicity)
Chief Complaint: Acute manic episode and agitation.
Major Surgical or Invasive Procedure: None.
History of Present Illness: 29yo male brought by police for pressured speech, grandiosity, and 4 nights without sleep.
Past Medical History: Healthy.
Brief Hospital Course: Patient stabilized with oral antipsychotic therapy and behavioral de-escalation. Sleep normalized.
Discharge Diagnosis: Bipolar I Disorder, manic episode.
Discharge Medications:
1. Olanzapine 10 mg QD
2. Valproate 500 mg
Discharge Condition:
Mental Status: Calm, oriented, denies SI/HI.
Discharge Instructions: Continue medications and rest at home."""
    },
    {
        "synthetic_id": "SYNTH-PSYCH-003-CONTRADICTION",
        "description": "Sumário psiquiátrico sintético com contradição psicofarmacológica grave (Nível IV): Lamotrigina suspensa por rash SJS mas prescrita na alta.",
        "service": "PSYCHIATRY",
        "is_synthetic": True,
        "text": """Service: PSYCHIATRY
Allergies: No Known Allergies
Chief Complaint: Depressive relapse.
Major Surgical or Invasive Procedure: None.
History of Present Illness: 41yo patient admitted with severe major depression.
Past Medical History: Unremarkable.
Brief Hospital Course: Patient was initially started on Lamotrigine, however during hospitalization Lamotrigine was permanently discontinued due to diffuse maculopapular rash concerning for Stevens-Johnson Syndrome (SJS). Switched to Sertraline 50 mg PO DAILY with good mood improvement.
Discharge Diagnosis: Major Depressive Disorder, recurrent, severe.
Discharge Medications:
1. Lamotrigine 50 mg PO DAILY
2. Sertraline 50 mg PO DAILY
Discharge Condition:
Mental Status: Alert, euthymic, denies SI/HI.
Discharge Instructions: Call 988 or go to nearest ED if suicidal thoughts return. Follow up with outpatient psychiatrist in 7 days."""
    }
]
