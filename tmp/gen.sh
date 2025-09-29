# Small test cases
./gen -n 2 -m 1 -type chain
./gen -n 2 -m 1 -type star
./gen -n 2 -m 1 -type random

./gen -n 5 -m 4 -type chain
./gen -n 5 -m 4 -type star
./gen -n 5 -m 5 -type cycle
./gen -n 5 -m 5 -type no_bridges
./gen -n 5 -m 7 -type random

# Medium test cases
./gen -n 100 -m 99 -type chain
./gen -n 100 -m 99 -type star
./gen -n 100 -m 100 -type cycle
./gen -n 100 -m 99 -type bridges
./gen -n 100 -m 100 -type no_bridges
./gen -n 100 -m 200 -type random

# Large test cases
./gen -n 100000 -m 99999 -type chain
./gen -n 100000 -m 99999 -type star
./gen -n 100000 -m 100000 -type cycle
./gen -n 775 -m 300000 -type complete  # Since n(n-1)/2 >= 300000 when n >= 775
./gen -n 100000 -m 299999 -type random
./gen -n 100000 -m 100000 -type no_bridges
./gen -n 100000 -m 100000 -type bridges

# Max size test cases
./gen -n 300000 -m 299999 -type chain
./gen -n 300000 -m 299999 -type star
./gen -n 775 -m 300000 -type complete
./gen -n 300000 -m 300000 -type random
./gen -n 300000 -m 300000 -type bridges
./gen -n 300000 -m 300000 -type no_bridges

# Additional random test cases
./gen -n 50000 -m 100000 -type random
./gen -n 200000 -m 250000 -type random
./gen -n 10000 -m 10000 -type cycle
./gen -n 10000 -m 9999 -type bridges
./gen -n 50000 -m 75000 -type random
./gen -n 100000 -m 199999 -type random
./gen -n 300000 -m 299999 -type bridges
./gen -n 300000 -m 450000 -type random  # Note m adjusted in code to max possible

# Edge cases
./gen -n 2 -m 1 -type chain
./gen -n 2 -m 1 -type no_bridges
./gen -n 2 -m 1 -type random

# Graphs with many bridges
./gen -n 99999 -m 99998 -type chain
./gen -n 1000 -m 999 -type chain
