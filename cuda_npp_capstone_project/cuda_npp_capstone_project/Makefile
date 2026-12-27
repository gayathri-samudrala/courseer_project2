NVCC := nvcc
CXXFLAGS := -std=c++17 -O3 -I/usr/local/cuda/include
LDFLAGS := -L/usr/local/cuda/lib64 -lnppif -lnppc -lcudart

TARGET := bin/image_processor
SRC := src/main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p bin
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -rf bin logs data/output

.PHONY: all clean
