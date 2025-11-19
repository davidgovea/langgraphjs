import { describe, it, expect } from "vitest";
import { z } from "zod";
import { tool } from "@langchain/core/tools";
import { HumanMessage } from "@langchain/core/messages";
import { ChatOpenAI } from "@langchain/openai";
import { createAgent } from "langchain";
import { createSupervisor } from "../supervisor.js";

describe("LangChain v1 Agent Integration", () => {
  it("should work with agents created via langchain createAgent", async () => {
    // Define a simple deterministic tool
    const weatherTool = tool(
      async (args) => {
        // Return static data for deterministic testing
        const weatherData: Record<string, string> = {
          "san francisco": "Sunny, 72°F",
          "new york": "Cloudy, 65°F",
          seattle: "Rainy, 58°F",
        };
        const location = args.location.toLowerCase();
        return (
          weatherData[location] || `Weather data not available for ${location}`
        );
      },
      {
        name: "get_weather",
        description: "Get the current weather for a given location",
        schema: z.object({
          location: z.string().describe("The location to get weather for"),
        }),
      }
    );

    // Define a math tool for the second agent
    const addTool = tool(
      async (args) => {
        return args.a + args.b;
      },
      {
        name: "add",
        description: "Add two numbers together",
        schema: z.object({
          a: z.number().describe("First number"),
          b: z.number().describe("Second number"),
        }),
      }
    );

    // Initialize ChatOpenAI model for supervisor (requires OPENAI_API_KEY in env)
    const supervisorModel = new ChatOpenAI({
      model: "gpt-4o-mini",
      temperature: 0,
    });

    // Create agents using langchain v1 createAgent with string model identifier
    const weatherAgent = createAgent({
      model: "openai:gpt-4o-mini",
      tools: [weatherTool],
      name: "weather_expert",
      systemPrompt: "You are a weather expert with access to weather data.",
    });

    const mathAgent = createAgent({
      model: "openai:gpt-4o-mini",
      tools: [addTool],
      name: "math_expert",
      systemPrompt: "You are a math expert. You can add numbers.",
    });

    // Create supervisor with v1 agents
    const workflow = createSupervisor({
      agents: [weatherAgent, mathAgent],
      model: supervisorModel,
      systemPrompt:
        "You are a team supervisor managing a weather expert and a math expert. " +
        "Route questions to the appropriate expert.",
    });

    // Compile the workflow
    const app = workflow.compile();
    expect(app).toBeDefined();

    // Test with a weather-related question
    const result = await app.invoke({
      messages: [
        new HumanMessage({
          content: "What's the weather like in San Francisco?",
        }),
      ],
    });

    expect(result).toBeDefined();
    expect(result.messages).toBeDefined();
    expect(result.messages.length).toBeGreaterThan(0);

    // Verify the response contains weather information
    const lastMessage = result.messages[result.messages.length - 1];
    const messageContent =
      typeof lastMessage.content === "string"
        ? lastMessage.content
        : JSON.stringify(lastMessage.content);
    expect(messageContent.toLowerCase()).toMatch(/weather|sunny|72|francisco/i);
  }, 30000); // 30 second timeout for API calls

  it("should handle multiple agent handoffs with langchain agents", async () => {
    // Define tools
    const searchTool = tool(
      async (args) => {
        // Mock search results
        const searchResults: Record<string, string> = {
          "climate change": "Climate change is a long-term shift in temperatures and weather patterns.",
          "renewable energy": "Renewable energy comes from natural sources that replenish faster than consumed.",
        };
        const query = args.query.toLowerCase();
        for (const [key, value] of Object.entries(searchResults)) {
          if (query.includes(key)) {
            return value;
          }
        }
        return `No results found for: ${args.query}`;
      },
      {
        name: "search",
        description: "Search for information on a topic",
        schema: z.object({
          query: z.string().describe("The search query"),
        }),
      }
    );

    const analyzeTool = tool(
      async (args) => {
        return `Analysis of "${args.topic}": This is a complex subject requiring further research.`;
      },
      {
        name: "analyze",
        description: "Analyze a given topic",
        schema: z.object({
          topic: z.string().describe("The topic to analyze"),
        }),
      }
    );

    const supervisorModel = new ChatOpenAI({
      model: "gpt-4o-mini",
      temperature: 0,
    });

    // Create v1 agents with string model identifier
    const researchAgent = createAgent({
      model: "openai:gpt-4o-mini",
      tools: [searchTool],
      name: "researcher",
      systemPrompt: "You are a research expert. Use the search tool to find information.",
    });

    const analysisAgent = createAgent({
      model: "openai:gpt-4o-mini",
      tools: [analyzeTool],
      name: "analyst",
      systemPrompt: "You are an analysis expert. Use the analyze tool to provide insights.",
    });

    // Create supervisor
    const workflow = createSupervisor({
      agents: [researchAgent, analysisAgent],
      model: supervisorModel,
      systemPrompt:
        "You are a supervisor. Route research questions to the researcher and analysis questions to the analyst.",
    });

    const app = workflow.compile();

    // Test with a question that might involve research
    const result = await app.invoke({
      messages: [
        new HumanMessage({
          content: "Tell me about climate change.",
        }),
      ],
    });

    expect(result).toBeDefined();
    expect(result.messages).toBeDefined();
    expect(result.messages.length).toBeGreaterThan(0);

    // Verify we got a response
    const lastMessage = result.messages[result.messages.length - 1];
    expect(lastMessage).toBeDefined();
    expect(lastMessage.content).toBeDefined();
  }, 30000); // 30 second timeout for API calls
});
