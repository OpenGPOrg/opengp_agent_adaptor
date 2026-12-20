// Access the executor's translation-unit-local HTTP helpers without changing OpenGP.
// Link with --gc-sections so inference and network code are not required.
#include "distributed/executor.cpp"
#include <cassert>

int main() {
    using namespace opengp;
    using namespace opengp::distributed;
    std::string input, err;
    std::getline(std::cin, input);
    server::JsonValue body;
    assert(server::JsonValue::parse(input, body, err));
    std::vector<perception::ChatMessage> messages;
    std::vector<std::string> tools;
    assert(extract_messages(body, messages, err));
    extract_tools(body, tools);
    assert(tools.size() == 1);
    perception::TokenizerConfig config;
    config.pre_tokenizer = "qwen2";
    const auto prompt = perception::PromptTemplate::format_messages(config, messages, tools);
    assert(prompt.find("<tools>") != std::string::npos);
    assert(prompt.find("multiply") != std::string::npos);
    if (messages.back().role == "tool") {
        const auto &call = messages.at(messages.size()-2).tool_calls.at(0);
        assert(call.id == messages.back().tool_call_id);
        assert(call.name == "multiply");
        assert(prompt.find("<tool_response>\n37500\n</tool_response>") != std::string::npos);
        std::cout << make_completion_json("two", 1, jstr(body, "model"), "37500", "stop", 15, 2);
    } else {
        server::StreamToolParser parser("call_opengp_1", true);
        parser.feed("<think>ignore</think><tool_ca");
        auto output = parser.feed(R"(ll>{"name":"multiply","arguments":{"a":1500,"b":25}}</tool_call>)");
        assert(output.tool_calls.size() == 1);
        std::cout << make_completion_json("one", 0, jstr(body, "model"), "", "tool_calls",
                                          10, 5, "ignore", output.tool_calls);
    }
}
