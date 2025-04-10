"use client"

import { useState } from "react"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Button } from "@/components/ui/button"
import { DecisionTreeConfig } from "./model-configs/decision-tree-config"
import { NeuralNetworkConfig } from "./model-configs/neural-network-config"
import { RandomForestConfig } from "./model-configs/random-forest-config"
import { Badge } from "@/components/ui/badge"
import { Check } from "lucide-react"

export function ModelSelector() {
  const [selectedModel, setSelectedModel] = useState("decision-tree")
  const [isConfigured, setIsConfigured] = useState(false)
  const [modelName, setModelName] = useState("")

  const handleSaveConfig = () => {
    // In a real app, this would save the configuration to state or backend
    setIsConfigured(true)
    setModelName(
      `${selectedModel
        .split("-")
        .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
        .join(" ")} Model`,
    )
  }

  return (
    <Card className="w-full">
      <CardHeader>
        <div className="flex items-center justify-between">
          <div>
            <CardTitle>Model Configuration</CardTitle>
            <CardDescription>Select and configure your machine learning model</CardDescription>
          </div>
          {isConfigured && (
            <Badge variant="outline" className="ml-2 px-3 py-1">
              <Check className="mr-1 h-3 w-3" /> Configured
            </Badge>
          )}
        </div>
      </CardHeader>
      <CardContent>
        <Tabs
          value={selectedModel}
          onValueChange={(value) => {
            setSelectedModel(value)
            setIsConfigured(false)
          }}
        >
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="decision-tree">Decision Tree</TabsTrigger>
            <TabsTrigger value="neural-network">Neural Network</TabsTrigger>
            <TabsTrigger value="random-forest">Random Forest</TabsTrigger>
          </TabsList>

          <TabsContent value="decision-tree">
            <DecisionTreeConfig />
          </TabsContent>

          <TabsContent value="neural-network">
            <NeuralNetworkConfig />
          </TabsContent>

          <TabsContent value="random-forest">
            <RandomForestConfig />
          </TabsContent>
        </Tabs>
      </CardContent>
      <CardFooter className="flex justify-between border-t p-4">
        <div className="text-sm text-muted-foreground">
          {isConfigured ? `Model "${modelName}" is configured` : "Model not configured yet"}
        </div>
        <Button onClick={handleSaveConfig}>Save Configuration</Button>
      </CardFooter>
    </Card>
  )
}
