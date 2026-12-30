"""What the model predicts, and how each hospital's codes map to it."""

# The five PTB-XL "superclasses" (used for the public benchmark) come first.
SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
FINDINGS = ["AFIB", "LBBB", "RBBB", "AVB1", "LVH", "PVC", "BRADY", "TACHY"]
CLASSES = SUPER + FINDINGS

NAMES = {
    "NORM": "Normal ECG",
    "MI": "Heart attack signs (new or old)",
    "STTC": "ST/T wave change (possible low blood flow)",
    "CD": "Electrical conduction problem",
    "HYP": "Enlarged or thickened heart",
    "AFIB": "Atrial fibrillation",
    "LBBB": "Left bundle branch block",
    "RBBB": "Right bundle branch block",
    "AVB1": "First degree AV block",
    "LVH": "Left ventricular hypertrophy",
    "PVC": "Extra ventricular beats",
    "BRADY": "Slow heart rhythm",
    "TACHY": "Fast heart rhythm",
}

# PTB-XL SCP-ECG code -> finding
PTBXL_FINDING = {
    "AFIB": "AFIB", "CLBBB": "LBBB", "CRBBB": "RBBB", "1AVB": "AVB1",
    "LVH": "LVH", "PVC": "PVC", "SBRAD": "BRADY", "STACH": "TACHY",
}

# SNOMED CT code (Chapman / Ningbo) -> our class. Only codes whose meaning
# matches a PTB-XL label closely. NORM, STTC, CD and HYP have no clean match.
SNOMED = {
    "164865005": "MI", "164889003": "AFIB", "164909002": "LBBB",
    "59118001": "RBBB", "270492004": "AVB1", "164873001": "LVH",
    "17338001": "PVC", "426177001": "BRADY", "427084000": "TACHY",
}

# Leads III, aVR, aVL and aVF are exact sums of leads I and II, so they add no
# information. We keep the 8 independent leads.
LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_IDX = [0, 1, 6, 7, 8, 9, 10, 11]
FS = 100          # samples per second
N_SAMPLES = 1000  # 10 seconds
