"""
Assumptions about data type

For sake of demonstration, patient data will follow the succeeding struct:

========================================================================================================
= Patient ID | Symptoms | Housing Stability | Employment | Education | Social Support | Access to care =
=------------|----------|-------------------|------------|-----------|----------------|----------------=
= Integer    | Set Y/N  | Ordinal           | Nominal    | Ordinal   | Ordinal        | Ordinal        =
========================================================================================================

Symptom values:
    Shortness of breath: Y/N
    Headache: Y/N
    Muscle pain: Y/N
    Chest pain: Y/N
    Cough: Y/N
    Fatigue: Y/N

Housing Stability Values:
    Stable
    Unstable
    Homeless

Employment Values:
    Employed
    Unemployed
    Retired
    Disabled

Education Values:
    No HS
    HS Diploma
    2/4 Year
    Graduate/Professional

Social Support Values:
    Strong
    Moderate
    Weak

Access to Care Values:
    Excellent
    Good
    Fair
    Poor

The possible categorical values were generated using Claude AI, and validated by me for sensibility. 
Presumably, these values would be pre-determined categories by researchers with a much stronger medical
background than myself. In any case, they represent a variety of data types, so adjustments would be trivial.


General Methodology:

We treat each patient as a vector, and use Gower distances to assign similarity between patients, then cluster 
them using hierarchical clustering. The Gower distance is a metric that can handle mixed data types (numerical,
categorical, ordinal) and is suitable for our patient data structure.
"""


# Can be used for hyperparameter tuning for calculating gower distances
SYMPTOM_weight = 1
HOUSING_STABILITY_weight = 1
EMPLOYMENT_weight = 1
EDUCATION_weight = 1
SOCIAL_SUPPORT_weight = 1
ACCESS_TO_CARE_weight = 1



housing_stability_values = {
    "Stable": 0,
    "Unstable": 1,
    "Homeless": 2
}

education_values = {
    "No HS": 0,
    "HS Diploma": 1,
    "2/4 Year": 2,
    "Graduate/Professional": 3
}

social_support_values = {
    "Strong": 0,
    "Moderate": 1,
    "Weak": 2
}

access_to_care_values = {
    "Excellent": 0,
    "Good": 1,
    "Fair": 2,
    "Poor": 3
}

_HOUSING_MAX_RANK = max(housing_stability_values.values())
_EDUCATION_MAX_RANK = max(education_values.values())
_SOCIAL_SUPPORT_MAX_RANK = max(social_support_values.values())
_ACCESS_TO_CARE_MAX_RANK = max(access_to_care_values.values())

class Patient:

    def __init__(self, id, shortbreath, headache, musclepain, chestpain, cough, fatigue, housing_stability, employment, education, social_support, access_to_care):
        self.id = id
        self.symptoms = {
            "shortbreath": shortbreath,
            "headache": headache,
            "musclepain": musclepain,
            "chestpain": chestpain,
            "cough": cough,
            "fatigue": fatigue
        }
        self.housing_stability = housing_stability_values.get(housing_stability, 0)
        self.employment = employment
        self.education = education_values.get(education, 0)
        self.social_support = social_support_values.get(social_support, 0)
        self.access_to_care = access_to_care_values.get(access_to_care, 0)

    def distance(self, other: "Patient") -> float:
        """Gower-style distance to another patient. Every sub-distance is
        normalized to [0, 1] BEFORE weighting, so weights are comparable
        across features regardless of each feature's raw scale."""
 
        # symptoms: fraction of the 6 symptoms that disagree (already in [0,1])
        n_symptoms = len(self.symptoms)
        symptom_mismatches = sum(
            1 for sym in self.symptoms if self.symptoms[sym] != other.symptoms[sym]
        )
        symptom_distance = symptom_mismatches / n_symptoms
 
        # ordinal fields: |rank difference| / max possible rank
        housing_distance = abs(self.housing_stability - other.housing_stability) / _HOUSING_MAX_RANK
        education_distance = abs(self.education - other.education) / _EDUCATION_MAX_RANK
        social_support_distance = abs(self.social_support - other.social_support) / _SOCIAL_SUPPORT_MAX_RANK
        access_to_care_distance = abs(self.access_to_care - other.access_to_care) / _ACCESS_TO_CARE_MAX_RANK
 
        # nominal field: simple match/mismatch, already in [0,1]
        employment_distance = 0.0 if self.employment == other.employment else 1.0
 
        weights = [
            SYMPTOM_weight, HOUSING_STABILITY_weight, EMPLOYMENT_weight,
            EDUCATION_weight, SOCIAL_SUPPORT_weight, ACCESS_TO_CARE_weight,
        ]
        distances = [
            symptom_distance, housing_distance, employment_distance,
            education_distance, social_support_distance, access_to_care_distance,
        ]
 
        # weighted average, divided by total weight so the result stays in [0,1]
        # regardless of what the weights are set to
        weighted_sum = sum(w * d for w, d in zip(weights, distances))
        gower_distance = weighted_sum / sum(weights)
        return gower_distance
    
class PatientCluster:
    """A cluster is just a bag of Patients, plus the operations needed
    for agglomerative merging: measuring distance to another cluster,
    merging, and producing a human-readable profile."""

    def __init__(self, patients):
        # always start from a list, even if it's a single patient
        self.members = list(patients)

    def __len__(self):
        return len(self.members)

    def distance_to(self, other: "PatientCluster", linkage="average"):
        """Distance between this cluster and another, using all pairwise
        patient-to-patient distances between the two clusters."""
        pairwise = [
            p1.distance(p2)
            for p1 in self.members
            for p2 in other.members
        ]
        if linkage == "average":
            return sum(pairwise) / len(pairwise)
        elif linkage == "complete":
            return max(pairwise)
        elif linkage == "single":
            return min(pairwise)
        else:
            raise ValueError(f"Unknown linkage: {linkage}")

    def merge(self, other: "PatientCluster") -> "PatientCluster":
        """Merging two clusters just means combining their members."""
        return PatientCluster(self.members + other.members)

    @property
    def medoid(self):
        """The single member with the smallest total distance to everyone
        else in the cluster."""
        best, best_total = None, float("inf")
        for candidate in self.members:
            total = sum(candidate.distance(p) for p in self.members if p is not candidate)
            if total < best_total:
                best, best_total = candidate, total
        return best

    def profile(self):
        """Human-readable summary: mean symptom rate, modal category per
        field, cluster size."""
        n = len(self.members)
        symptom_rates = {
            sym: sum(p.symptoms[sym] for p in self.members) / n
            for sym in self.members[0].symptoms
        }

        def mode_of(attr):
            values = [getattr(p, attr) for p in self.members]
            return max(set(values), key=values.count)

        return {
            "n_patients": n,
            "symptom_rates": symptom_rates,
            "modal_housing_stability": mode_of("housing_stability"),
            "modal_employment": mode_of("employment"),
            "modal_education": mode_of("education"),
            "modal_social_support": mode_of("social_support"),
            "modal_access_to_care": mode_of("access_to_care"),
        }

def hierarchical_cluster(patients, linkage="average"):
    """
    Returns
    -------
    merge_history : list of (cluster_a, cluster_b, distance_at_merge)
        The full sequence of merges, in order.
    snapshots : dict[int, list[PatientCluster]]
        Maps k -> the list of clusters that existed when exactly k clusters
        remained. snapshots[n] is everyone as singletons; snapshots[1] is
        everyone merged into one cluster.
    """
    clusters = [PatientCluster([p]) for p in patients]
    merge_history = []
    snapshots = {len(clusters): list(clusters)}

    while len(clusters) > 1:
        best_pair, best_dist = None, float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = clusters[i].distance_to(clusters[j], linkage=linkage)
                if d < best_dist:
                    best_pair, best_dist = (i, j), d

        i, j = best_pair
        merged = clusters[i].merge(clusters[j])
        merge_history.append((clusters[i], clusters[j], best_dist))

        clusters = [c for idx, c in enumerate(clusters) if idx not in (i, j)]
        clusters.append(merged)
        snapshots[len(clusters)] = list(clusters) 

    return merge_history, snapshots  


def clusters_at_k(snapshots, k):
    """Retrieve the cluster list for a specific k, with an error if
    that k was never produced (e.g. k <= 0 or k > n_patients)."""
    if k not in snapshots:
        raise ValueError(f"No snapshot for k={k}. Valid range is 1 to {max(snapshots)}.")
    return snapshots[k]


