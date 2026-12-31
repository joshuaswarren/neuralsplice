CXX ?= g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -pthread
LDFLAGS  := -lhailort -pthread

all: hailo_hub_core

hailo_hub_core: hailo_hub_core.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f hailo_hub_core
