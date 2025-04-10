"use client"

import { useState } from "react"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ArrowRight, Upload, Download } from "lucide-react"

export function PredictionPanel() {
  const [predictionMethod, setPredictionMethod] = useState("single")
  const [selectedModel, setSelectedModel] = useState("decision-tree")
  const [predictionResult, setPredictionResult] = useState<any>(null)

  const handlePredict = () => {
    // Simulate prediction result
    if (predictionMethod === "single") {
      setPredictionResult({
        prediction: 1,
        probability: 0.87,
        confidence: "High",
      })
    } else {
      setPredictionResult({
        count: 50,
        accuracy: "92%",
        time: "0.35s",
      })
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Make Predictions</CardTitle>
        <CardDescription>Use trained models to make predictions on new data</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="mb-4">
          <Label htmlFor="model-select-pred" className="mb-2 block">
            Select Model
          </Label>
          <Select value={selectedModel} onValueChange={setSelectedModel}>
            <SelectTrigger id="model-select-pred">
              <SelectValue placeholder="Select model" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="decision-tree">Decision Tree</SelectItem>
              <SelectItem value="neural-network">Neural Network</SelectItem>
              <SelectItem value="random-forest">Random Forest</SelectItem>
            </SelectContent>
          </Select>
        </div>

        <Tabs value={predictionMethod} onValueChange={setPredictionMethod}>
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="single">Single Prediction</TabsTrigger>
            <TabsTrigger value="batch">Batch Prediction</TabsTrigger>
          </TabsList>

          <TabsContent value="single" className="space-y-4 pt-4">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-2">
                <Label htmlFor="feature1">Feature 1</Label>
                <Input id="feature1" type="number" placeholder="Enter value" />
              </div>
              <div className="space-y-2">
                <Label htmlFor="feature2">Feature 2</Label>
                <Input id="feature2" type="number" placeholder="Enter value" />
              </div>
              <div className="space-y-2">
                <Label htmlFor="feature3">Feature 3</Label>
                <Input id="feature3" type="number" placeholder="Enter value" />
              </div>
              <div className="space-y-2">
                <Label htmlFor="feature4">Feature 4</Label>
                <Input id="feature4" type="number" placeholder="Enter value" />
              </div>
              <div className="space-y-2">
                <Label htmlFor="feature5">Feature 5</Label>
                <Input id="feature5" type="number" placeholder="Enter value" />
              </div>
            </div>

            <Button className="w-full" onClick={handlePredict}>
              <ArrowRight className="mr-2 h-4 w-4" />
              Predict
            </Button>

            {predictionResult && (
              <div className="mt-4 p-4 rounded-md bg-muted">
                <h3 className="text-sm font-medium mb-2">Prediction Result</h3>
                <div className="grid grid-cols-3 gap-4">
                  <div>
                    <div className="text-xs text-muted-foreground">Prediction</div>
                    <div className="text-lg font-bold">Class {predictionResult.prediction}</div>
                  </div>
                  <div>
                    <div className="text-xs text-muted-foreground">Probability</div>
                    <div className="text-lg font-bold">{(predictionResult.probability * 100).toFixed(1)}%</div>
                  </div>
                  <div>
                    <div className="text-xs text-muted-foreground">Confidence</div>
                    <div className="text-lg font-bold">{predictionResult.confidence}</div>
                  </div>
                </div>
              </div>
            )}
          </TabsContent>

          <TabsContent value="batch" className="space-y-4 pt-4">
            <div className="grid w-full max-w-sm items-center gap-1.5">
              <Label htmlFor="batch-file">Upload CSV File</Label>
              <div className="flex items-center gap-2">
                <Input id="batch-file" type="file" accept=".csv" />
                <Button size="sm">
                  <Upload className="mr-2 h-4 w-4" />
                  Upload
                </Button>
              </div>
            </div>

            <Button className="w-full" onClick={handlePredict}>
              <ArrowRight className="mr-2 h-4 w-4" />
              Run Batch Prediction
            </Button>

            {predictionResult && (
              <div className="mt-4 p-4 rounded-md bg-muted">
                <h3 className="text-sm font-medium mb-2">Batch Prediction Results</h3>
                <div className="grid grid-cols-3 gap-4">
                  <div>
                    <div className="text-xs text-muted-foreground">Samples Processed</div>
                    <div className="text-lg font-bold">{predictionResult.count}</div>
                  </div>
                  <div>
                    <div className="text-xs text-muted-foreground">Accuracy</div>
                    <div className="text-lg font-bold">{predictionResult.accuracy}</div>
                  </div>
                  <div>
                    <div className="text-xs text-muted-foreground">Processing Time</div>
                    <div className="text-lg font-bold">{predictionResult.time}</div>
                  </div>
                </div>
                <div className="mt-4">
                  <Button variant="outline" size="sm" className="w-full">
                    <Download className="mr-2 h-4 w-4" />
                    Download Results
                  </Button>
                </div>
              </div>
            )}
          </TabsContent>
        </Tabs>
      </CardContent>
      <CardFooter className="border-t p-4">
        <p className="text-sm text-muted-foreground">
          Predictions are made using the selected model. For batch predictions, ensure your CSV file has the same format
          as your training data.
        </p>
      </CardFooter>
    </Card>
  )
}
