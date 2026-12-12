#include <stan/io/json/json_data.hpp>
#include <stan/model/model_base.hpp>
#include <test/test-models/good/model/sizedtypes.hpp>
#include <rapidjson/document.h>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

void expect_matrix(const rapidjson::Value& type, int rows, int cols) {
  ASSERT_TRUE(type.IsObject());
  ASSERT_TRUE(type.HasMember("name"));
  EXPECT_STREQ("matrix", type["name"].GetString());
  ASSERT_TRUE(type.HasMember("rows"));
  ASSERT_TRUE(type.HasMember("cols"));
  EXPECT_EQ(rows, type["rows"].GetInt());
  EXPECT_EQ(cols, type["cols"].GetInt());
}

void expect_vector(const rapidjson::Value& type, int length) {
  ASSERT_TRUE(type.IsObject());
  ASSERT_TRUE(type.HasMember("name"));
  EXPECT_STREQ("vector", type["name"].GetString());
  ASSERT_TRUE(type.HasMember("length"));
  EXPECT_EQ(length, type["length"].GetInt());
}

void expect_two_field_tuple(const rapidjson::Value& type) {
  ASSERT_TRUE(type.IsObject());
  ASSERT_TRUE(type.HasMember("name"));
  ASSERT_TRUE(type["name"].IsString());
  EXPECT_STREQ("tuple", type["name"].GetString());
  ASSERT_TRUE(type.HasMember("element_types"));
  const auto& elements = type["element_types"];
  ASSERT_TRUE(elements.IsArray());
  ASSERT_EQ(2, elements.Size());
  ASSERT_TRUE(type.HasMember("num_elements"));
  const auto& count = type["num_elements"];
  ASSERT_TRUE(count.IsString());
  ASSERT_EQ(std::to_string(elements.Size()),
            std::string(count.GetString(), count.GetStringLength()));
}

void expect_nested_tuple(const rapidjson::Value& type, int n, int k) {
  ASSERT_NO_FATAL_FAILURE(expect_two_field_tuple(type));
  const auto& elements = type["element_types"];
  expect_matrix(elements[0], n, 0);
  ASSERT_NO_FATAL_FAILURE(expect_two_field_tuple(elements[1]));
  const auto& nested = elements[1]["element_types"];
  EXPECT_STREQ("real", nested[0]["name"].GetString());
  expect_vector(nested[1], k);
}

void expect_metadata(const std::string& json, int n, int k, int a, int j,
                     bool constrained) {
  rapidjson::Document metadata;
  metadata.Parse(json.c_str());
  ASSERT_FALSE(metadata.HasParseError());
  ASSERT_TRUE(metadata.IsArray());
  const std::vector<std::string> names{
      "scalar", "empty_columns", "empty_rows", "empty_array", "dense",
      "weights", "corr", "empty_corrs", "derived_empty", "nested", "tuples",
      "result"};
  ASSERT_EQ(names.size(), metadata.Size());
  for (rapidjson::SizeType i = 0; i < metadata.Size(); ++i) {
    ASSERT_TRUE(metadata[i].HasMember("name"));
    EXPECT_EQ(names[i], metadata[i]["name"].GetString());
    ASSERT_TRUE(metadata[i].HasMember("block"));
    EXPECT_STREQ(i < 8 ? "parameters"
                      : (i < 11 ? "transformed_parameters"
                                : "generated_quantities"),
                 metadata[i]["block"].GetString());
    ASSERT_TRUE(metadata[i].HasMember("type"));
  }
  EXPECT_STREQ("real", metadata[0]["type"]["name"].GetString());
  expect_matrix(metadata[1]["type"], n, 0);
  expect_matrix(metadata[2]["type"], 0, n);
  EXPECT_STREQ("array", metadata[3]["type"]["name"].GetString());
  EXPECT_EQ(0, metadata[3]["type"]["length"].GetInt());
  expect_matrix(metadata[3]["type"]["element_type"], n, 2);
  expect_matrix(metadata[4]["type"], n, 2);
  expect_vector(metadata[5]["type"], constrained ? k : k - 1);
  if (constrained) {
    expect_matrix(metadata[6]["type"], k, k);
    expect_matrix(metadata[7]["type"]["element_type"], k, k);
  } else {
    expect_vector(metadata[6]["type"], k * (k - 1) / 2);
    expect_vector(metadata[7]["type"]["element_type"], k * (k - 1) / 2);
  }
  EXPECT_STREQ("array", metadata[7]["type"]["name"].GetString());
  EXPECT_EQ(0, metadata[7]["type"]["length"].GetInt());
  expect_matrix(metadata[8]["type"], j, 0);
  ASSERT_NO_FATAL_FAILURE(expect_nested_tuple(metadata[9]["type"], n, k));
  EXPECT_STREQ("array", metadata[10]["type"]["name"].GetString());
  EXPECT_EQ(a, metadata[10]["type"]["length"].GetInt());
  ASSERT_NO_FATAL_FAILURE(
      expect_nested_tuple(metadata[10]["type"]["element_type"], n, k));
  EXPECT_STREQ("real", metadata[11]["type"]["name"].GetString());
}

}  // namespace

TEST(model, modelBaseSizedtypesGeneratedDispatch) {
  std::istringstream input1(R"({"N":2,"K":3,"A":0,"labels":[1,3]})");
  std::istringstream input2(R"({"N":3,"K":4,"A":2,"labels":[2,3]})");
  stan::json::json_data data1(input1);
  stan::json::json_data data2(input2);
  std::ostringstream messages;
  stan_model model1(data1, 123, &messages);
  stan_model model2(data2, 456, &messages);
  const stan::model::model_base& base1 = model1;
  const stan::model::model_base* base2 = &model2;

  // The generated methods have no override annotation and need no CRTP
  // forwarding. Exercise both const references and pointers to the base.
  EXPECT_EQ(model1.get_constrained_sizedtypes(),
            base1.get_constrained_sizedtypes());
  EXPECT_EQ(model1.get_unconstrained_sizedtypes(),
            base1.get_unconstrained_sizedtypes());
  expect_metadata(base1.get_constrained_sizedtypes(), 2, 3, 0, 4, true);
  expect_metadata(base1.get_unconstrained_sizedtypes(), 2, 3, 0, 4, false);
  expect_metadata(base2->get_constrained_sizedtypes(), 3, 4, 2, 5, true);
  expect_metadata(base2->get_unconstrained_sizedtypes(), 3, 4, 2, 5, false);
  expect_metadata(base1.get_constrained_sizedtypes(), 2, 3, 0, 4, true);

  // The fixture rejects in every numerical block. Metadata must neither
  // execute those blocks nor emit their errors to the model's message stream.
  EXPECT_TRUE(messages.str().empty());
}

TEST(model, modelBaseSizedtypesTransformedDataBinding) {
  std::istringstream input1(R"({"N":2,"K":3,"A":0,"labels":[0,0]})");
  std::istringstream input2(R"({"N":2,"K":3,"A":0,"labels":[2,3]})");
  stan::json::json_data data1(input1);
  stan::json::json_data data2(input2);
  stan_model model1(data1, 123, nullptr);
  stan_model model2(data2, 123, nullptr);
  const stan::model::model_base& base1 = model1;
  const stan::model::model_base& base2 = model2;
  expect_metadata(base1.get_constrained_sizedtypes(), 2, 3, 0, 0, true);
  expect_metadata(base2.get_constrained_sizedtypes(), 2, 3, 0, 5, true);
  expect_metadata(base1.get_unconstrained_sizedtypes(), 2, 3, 0, 0, false);
  expect_metadata(base2.get_unconstrained_sizedtypes(), 2, 3, 0, 5, false);
}
