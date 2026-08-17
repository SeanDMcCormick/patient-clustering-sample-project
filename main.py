"""
main.py
-------
Generates a synthetic patient cohort, clusters it with the existing
hierarchical_cluster() from patient.py, and saves the cluster assignments
to a CSV file.

Run: python3 main.py
"""

import csv

from synthetic_data import generate_synthetic_patients
from patient import (
    hierarchical_cluster, clusters_at_k,
    housing_stability_values, education_values, social_support_values, access_to_care_values,
)

K = 4  # number of clusters to cut the tree into


def main():
    patients, true_archetype = generate_synthetic_patients(n=120, seed=42)
    print(f"Generated {len(patients)} synthetic patients.")

    merge_history, snapshots = hierarchical_cluster(patients, linkage="average")
    clusters = clusters_at_k(snapshots, K)
    print(f"Clustered into k={K} groups.\n")

    for idx, cluster in enumerate(clusters):
        print(f"Cluster {idx}: {len(cluster)} patients, medoid = Patient {cluster.medoid.id}")

    # reverse the value dicts (already defined in patient.py) so we can
    # write human-readable labels instead of the internal numeric ranks
    rev_housing = {v: k for k, v in housing_stability_values.items()}
    rev_education = {v: k for k, v in education_values.items()}
    rev_social = {v: k for k, v in social_support_values.items()}
    rev_access = {v: k for k, v in access_to_care_values.items()}

    with open("patient_clusters.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "patient_id", "shortbreath", "headache", "musclepain", "chestpain", "cough", "fatigue",
            "housing_stability", "employment", "education", "social_support", "access_to_care",
            "cluster",
        ])
        for idx, cluster in enumerate(clusters):
            for p in cluster.members:
                writer.writerow([
                    p.id, p.symptoms["shortbreath"], p.symptoms["headache"], p.symptoms["musclepain"],
                    p.symptoms["chestpain"], p.symptoms["cough"], p.symptoms["fatigue"],
                    rev_housing[p.housing_stability], p.employment, rev_education[p.education],
                    rev_social[p.social_support], rev_access[p.access_to_care],
                    idx,
                ])

    print("\nSaved cluster assignments to patient_clusters.csv")


if __name__ == "__main__":
    main()