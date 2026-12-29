\# Atlas: vector search from scratch (C++17)



An HNSW approximate nearest-neighbour index with no external libraries,

benchmarked against exact search.



\*\*Live demo:\*\* https://rishustri.github.io/Atlas/



\## Run

```
Requires a C++ compiler

g++ -O3 -std=c++17 src/bench.cpp -o bench

./bench

```



\## Result

On synthetic clustered data (20,000 vectors, 64 dimensions), diverse

neighbour selection raised recall@10 at ef=20 from 81.5% to 98.6%.

Full output: \[docs/results.txt](docs/results.txt)



\## Limitations
Tested only on synthetic data so far

No deletion, no persistence, inserts are not thread-safe, L2 distance only.



\## Reference

Malkov and Yashunin, "Efficient and robust approximate nearest neighbor

search using Hierarchical Navigable Small World graphs" (arXiv:1603.09320).

