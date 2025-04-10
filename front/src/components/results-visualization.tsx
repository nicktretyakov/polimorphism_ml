"use client"

import { useState } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Label } from "@/components/ui/label"

export function ResultsVisualization() {
  const [visualizationType, setVisualizationType] = useState("metrics")
  const [selectedModel, setSelectedModel] = useState("decision-tree")

  return (
    <Card className="w-full">
      <CardHeader>
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <CardTitle>Model Evaluation</CardTitle>
            <CardDescription>Visualize model performance and results</CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <Label htmlFor="model-select">Model:</Label>
            <Select value={selectedModel} onValueChange={setSelectedModel}>
              <SelectTrigger id="model-select" className="w-[180px]">
                <SelectValue placeholder="Select model" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="decision-tree">Decision Tree</SelectItem>
                <SelectItem value="neural-network">Neural Network</SelectItem>
                <SelectItem value="random-forest">Random Forest</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>
      </CardHeader>
      <CardContent>
        <Tabs value={visualizationType} onValueChange={setVisualizationType}>
          <TabsList className="grid w-full grid-cols-4">
            <TabsTrigger value="metrics">Metrics</TabsTrigger>
            <TabsTrigger value="confusion">Confusion Matrix</TabsTrigger>
            <TabsTrigger value="learning">Learning Curves</TabsTrigger>
            <TabsTrigger value="feature">Feature Importance</TabsTrigger>
          </TabsList>

          <TabsContent value="metrics" className="pt-4">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <MetricCard title="Accuracy" value="92.5%" change="+2.3%" />
              <MetricCard title="Precision" value="0.89" change="+0.05" />
              <MetricCard title="Recall" value="0.91" change="+0.03" />
              <MetricCard title="F1 Score" value="0.90" change="+0.04" />
            </div>

            <div className="mt-6 rounded-md bg-muted p-4">
              <h3 className="text-sm font-medium mb-2">Classification Report</h3>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-border">
                  <thead>
                    <tr>
                      <th className="px-4 py-2 text-left text-xs font-medium text-muted-foreground">Class</th>
                      <th className="px-4 py-2 text-left text-xs font-medium text-muted-foreground">Precision</th>
                      <th className="px-4 py-2 text-left text-xs font-medium text-muted-foreground">Recall</th>
                      <th className="px-4 py-2 text-left text-xs font-medium text-muted-foreground">F1-Score</th>
                      <th className="px-4 py-2 text-left text-xs font-medium text-muted-foreground">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    <tr>
                      <td className="px-4 py-2 text-sm">Class 0</td>
                      <td className="px-4 py-2 text-sm">0.92</td>
                      <td className="px-4 py-2 text-sm">0.88</td>
                      <td className="px-4 py-2 text-sm">0.90</td>
                      <td className="px-4 py-2 text-sm">120</td>
                    </tr>
                    <tr>
                      <td className="px-4 py-2 text-sm">Class 1</td>
                      <td className="px-4 py-2 text-sm">0.86</td>
                      <td className="px-4 py-2 text-sm">0.94</td>
                      <td className="px-4 py-2 text-sm">0.90</td>
                      <td className="px-4 py-2 text-sm">80</td>
                    </tr>
                    <tr className="bg-muted/50">
                      <td className="px-4 py-2 text-sm font-medium">Average</td>
                      <td className="px-4 py-2 text-sm font-medium">0.89</td>
                      <td className="px-4 py-2 text-sm font-medium">0.91</td>
                      <td className="px-4 py-2 text-sm font-medium">0.90</td>
                      <td className="px-4 py-2 text-sm font-medium">200</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="confusion" className="pt-4">
            <div className="flex justify-center">
              <div className="w-full max-w-md">
                <h3 className="text-sm font-medium mb-2 text-center">Confusion Matrix</h3>
                <div className="grid grid-cols-[auto_repeat(2,1fr)] gap-1">
                  <div className="flex items-center justify-center p-2 font-medium text-sm"></div>
                  <div className="flex items-center justify-center p-2 font-medium text-sm bg-muted">Predicted 0</div>
                  <div className="flex items-center justify-center p-2 font-medium text-sm bg-muted">Predicted 1</div>

                  <div className="flex items-center justify-center p-2 font-medium text-sm bg-muted">Actual 0</div>
                  <div className="flex items-center justify-center p-4 text-lg font-bold bg-green-100">105</div>
                  <div className="flex items-center justify-center p-4 text-lg font-bold bg-red-100">15</div>

                  <div className="flex items-center justify-center p-2 font-medium text-sm bg-muted">Actual 1</div>
                  <div className="flex items-center justify-center p-4 text-lg font-bold bg-red-100">5</div>
                  <div className="flex items-center justify-center p-4 text-lg font-bold bg-green-100">75</div>
                </div>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="learning" className="pt-4">
            <div className="h-[300px] w-full bg-muted rounded-md flex items-center justify-center">
              <p className="text-muted-foreground">Learning curve visualization would appear here</p>
              {/* In a real implementation, we would use a charting library like Chart.js or Recharts */}
            </div>
          </TabsContent>

          <TabsContent value="feature" className="pt-4">
            <div className="space-y-4">
              <h3 className="text-sm font-medium">Feature Importance</h3>
              <div className="space-y-2">
                <FeatureBar name="Feature 1" value={0.35} />
                <FeatureBar name="Feature 2" value={0.25} />
                <FeatureBar name="Feature 3" value={0.18} />
                <FeatureBar name="Feature 4" value={0.12} />
                <FeatureBar name="Feature 5" value={0.1} />
              </div>
            </div>
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  )
}

function MetricCard({ title, value, change }: { title: string; value: string; change: string }) {
  const isPositive = change.startsWith("+")

  return (
    <div className="rounded-md border p-4">
      <div className="text-sm font-medium text-muted-foreground">{title}</div>
      <div className="text-2xl font-bold mt-1">{value}</div>
      <div className={`text-xs mt-1 ${isPositive ? "text-green-500" : "text-red-500"}`}>{change} from previous</div>
    </div>
  )
}

function FeatureBar({ name, value }: { name: string; value: number }) {
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-sm">
        <span>{name}</span>
        <span className="font-medium">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="w-full bg-muted rounded-full h-2.5">
        <div className="bg-primary h-2.5 rounded-full" style={{ width: `${value * 100}%` }}></div>
      </div>
    </div>
  )
}
