targetScope = 'resourceGroup'

@description('Prefix for resource names.')
param environmentName string

@description('Region for the Foundry resource. The Decisions API is not available in every region where the models deploy (eastus2, for example).')
@allowed(['eastus', 'northcentralus', 'westus3', 'swedencentral'])
param location string = 'eastus'

@description('Object ID of the person or identity that runs the samples. azd fills this in for you.')
param principalId string

@description('User for a signed-in person, ServicePrincipal for CI.')
param principalType string = 'User'

@description('Capacity for each deployment, in thousands of tokens per minute.')
param capacity int = 50

var token = toLower(uniqueString(subscription().id, resourceGroup().id, environmentName))
var accountName = 'decisions-${token}'

// One Foundry (AIServices) resource serves both models.
// Local auth is off, so the samples use Microsoft Entra ID through DefaultAzureCredential. No keys.
resource account 'Microsoft.CognitiveServices/accounts@2025-06-01' = {
  name: accountName
  location: location
  kind: 'AIServices'
  sku: { name: 'S0' }
  identity: { type: 'SystemAssigned' }
  properties: {
    customSubDomainName: accountName
    disableLocalAuth: true
    publicNetworkAccess: 'Enabled'
    allowProjectManagement: true
  }
  tags: { 'azd-env-name': environmentName }
}

// The decision model answers the questions. Every sample uses it.
resource decision 'Microsoft.CognitiveServices/accounts/deployments@2025-06-01' = {
  parent: account
  name: 'gpt-6-luna'
  sku: { name: 'GlobalStandard', capacity: capacity }
  properties: {
    model: { format: 'OpenAI', name: 'gpt-6-luna', version: '2026-09-22' }
  }
}

// The chat model is for 02-route.cs and 04-tool.cs. Deployments on one account run one at a time.
resource chat 'Microsoft.CognitiveServices/accounts/deployments@2025-06-01' = {
  parent: account
  name: 'gpt-6.1-sol'
  dependsOn: [decision]
  sku: { name: 'GlobalStandard', capacity: capacity }
  properties: {
    model: { format: 'OpenAI', name: 'gpt-6.1-sol', version: '2026-09-29' }
  }
}

// Foundry User (formerly Azure AI User) covers model inference.
resource inference 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: account
  name: guid(account.id, principalId, '53ca6127-db72-4b80-b1b0-d745d6d5456d')
  properties: {
    principalId: principalId
    principalType: principalType
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '53ca6127-db72-4b80-b1b0-d745d6d5456d')
  }
}

output AZURE_OPENAI_ENDPOINT string = 'https://${accountName}.cognitiveservices.azure.com/'
output AZURE_OPENAI_DECISION_DEPLOYMENT string = decision.name
output AZURE_OPENAI_CHAT_DEPLOYMENT string = chat.name