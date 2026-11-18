CXX = g++

CXXFLAGS = -std=c++20 -Wall -Wextra -pthread \
					 -I. \
					 -I./Revea \
					 -I./Entrypoint \

SRC_DIR = Revea EntryPoint
BUILD_DIR = build

SRC = $(shell find $(SRC_DIR) -name '*.cpp')
OBJ = $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SRC))

TARGET = revea

all: $(TARGET)

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $(TARGET)

run: all
	./$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all clean run