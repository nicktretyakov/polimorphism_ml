import { ModelSelector } from "@/components/model-selector"
import { DatasetUploader } from "@/components/dataset-uploader"
import { TrainingPanel } from "@/components/training-panel"
import { ResultsVisualization } from "@/components/results-visualization"
import { PredictionPanel } from "@/components/prediction-panel"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"

export default function Home() {
  return (
    <div className="container mx-auto py-8">
      <h1 className="text-3xl font-bold mb-6">Machine Learning Framework</h1>

      <Tabs defaultValue="dataset" className="w-full">
        <TabsList className="grid w-full grid-cols-4">
          <TabsTrigger value="dataset">Dataset</TabsTrigger>
          <TabsTrigger value="model">Model</TabsTrigger>
          <TabsTrigger value="training">Training</TabsTrigger>
          <TabsTrigger value="results">Results</TabsTrigger>
        </TabsList>

        <TabsContent value="dataset" className="mt-6">
          <DatasetUploader />
        </TabsContent>

        <TabsContent value="model" className="mt-6">
          <ModelSelector />
        </TabsContent>

        <TabsContent value="training" className="mt-6">
          <TrainingPanel />
        </TabsContent>

        <TabsContent value="results" className="mt-6">
          <div className="grid grid-cols-1 gap-6">
            <ResultsVisualization />
            <PredictionPanel />
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}
