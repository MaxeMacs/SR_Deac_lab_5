Selectam din datasetul movies.csv cele mai populare 1000 de filme, filtrate dupa popularity index. 

Pentru filme selectam din dataset, popularity index, numele si descrierea. 

Am preprocesat descrierile filmelor pentru a le face compatibile cu vectorizorul TF-IDF, folosind simplelemma pentru lematizare, re pentru a elimina caracterele speciale si html pentru a elimina tag-urile html.

Am calculat matricea de similaritate cosine folosind libraria sklearn si am afisat informatii precum dimensiunea matricei si numarul de intrari nule.

Perechea highlighted este Toy Story si Toy Story 3 cu o similaritate a descrierilor de 0.5121 care a fost selectata in urma calcularii similaritatii filmelor. 

