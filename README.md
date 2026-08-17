# patient-clustering-sample-project
A sample project for the MIS GRA position



Sample grouping analysis:

Using K=4 clusters and a default value of 1 for each of the weights, we end up with the clusterings shown in patient_clusters.csv

The four groups can be roughly defined as follows:

Cluster 0 has 3 members, who are employed yet homeless/in an unstable housing situation

Cluster 1 has 32 members, and is almost entirely unemployed

Cluster 2 has 54 members, is Mostly employed and has stable housing

Cluster 3 has 31 members, is entirely disabled/retired

The clusters show an over-reliance on economic status. Hyperparameter tuning would likely need to increase reliance on symptoms/other factors.

This is also likely caused in part by the metrics used for representing symptoms, which could be more descriptive (ie using more symptoms/using scales for severity of symptoms), and/or a lackluster synthetic data generation algorithm.